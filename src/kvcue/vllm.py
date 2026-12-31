"""One direct vLLM origin. A successful warm-up is not evidence of a cache hit."""

import asyncio
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from urllib.parse import urlsplit

import httpx

_RUNNING = "vllm:num_requests_running"
_WAITING = "vllm:num_requests_waiting"
_CONFIG = "vllm:cache_config_info"
_COMPUTED = "vllm:request_prefill_kv_computed_tokens_sum"
_SAMPLE_PREFIXES = (_CONFIG, _COMPUTED, _RUNNING + "{", _WAITING + "{")
# vLLM exports both gauges with identical labels. Any unknown value means busy.
_LABEL = r'[a-zA-Z_]\w*="(?:[^"\\]|\\.)*"'
_IDLE = re.compile(
    rf"({_RUNNING}|{_WAITING}(?:_by_reason)?)"
    rf"(\{{(?:{_LABEL}(?:,{_LABEL})*)?\}})?\s+0(?:\.0+)?(?:\s+\d+)?"
)
_SAMPLE = re.compile(
    rf"({_CONFIG}|{_COMPUTED}|{_RUNNING}|{_WAITING})\{{({_LABEL}(?:,{_LABEL})*)\}}"
    r"\s+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?)(?:\s+[0-9]+)?"
)


@dataclass(frozen=True, slots=True)
class CacheSample:
    """Worker-level capacity and cumulative new prefill tokens, never a prefix hit count."""

    capacity: int
    block_size: int
    computed: int
    engine: str


def _cache_sample(text: str, model: str) -> CacheSample | None:
    """Accept only a single engine's unambiguous prefix-cache metrics."""
    series = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith(_SAMPLE_PREFIXES):
            continue
        if len(line) > 65536:
            return None
        match = _SAMPLE.fullmatch(line)
        if not match:
            return None
        name, raw_labels, raw_value = match.groups()
        if name in series or len(raw_value) > 48:
            return None
        labels = {}
        for field in re.findall(_LABEL, raw_labels):
            key, quoted = field.split("=", 1)
            if key in labels:
                return None
            labels[key] = quoted[1:-1]
        if labels.get("model_name", model) != model:
            return None
        series[name] = labels, Decimal(raw_value)
    if _CONFIG not in series or _COMPUTED not in series:
        return None
    config, enabled = series[_CONFIG]
    prefill, computed = series[_COMPUTED]
    engine = config.get("engine", "")
    if (
        enabled != 1
        or config.get("enable_prefix_caching", "").lower() != "true"
        or not re.fullmatch(r"[0-9]{1,20}", engine)
        or prefill.get("engine") != engine
        or any(tags.get("engine", engine) != engine for tags, _ in series.values())
        or computed > 2**53
        or computed != computed.to_integral_value()
    ):
        return None

    def positive(key: str) -> int:
        value = config.get(key, "")
        return int(value) if re.fullmatch(r"[0-9]{1,16}", value) else 0

    block_size = positive("block_size")
    # Newer vLLM versions publish a group-aware capacity directly in tokens.
    if config.get("kv_cache_size_tokens") in (None, "None"):
        capacity = positive("num_gpu_blocks") * block_size
    else:
        capacity = positive("kv_cache_size_tokens")
    if not 0 < block_size <= capacity <= 2**53:
        return None
    return CacheSample(capacity, block_size, int(computed), engine)


def _origin(value: str) -> str:
    if isinstance(value, str) and value.isascii() and not re.search(r"[\s\\?#@%\x00-\x1f]", value):
        try:
            url = urlsplit(value)
            if (
                url.hostname
                and url.port != 0
                and not url.netloc.endswith(":")
                and url.path in ("", "/", "/v1", "/v1/")
                and (
                    url.scheme == "https"
                    or url.scheme == "http"
                    and url.hostname in ("localhost", "127.0.0.1", "::1")
                )
            ):
                return str(httpx.URL(f"{url.scheme}://{url.netloc}"))
        except (ValueError, httpx.InvalidURL):
            pass
    raise ValueError("Expected an HTTPS vLLM origin or a loopback HTTP origin")


def _idle(text: str) -> bool:
    series = {_RUNNING: set(), _WAITING: set()}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith((_RUNNING, _WAITING)):
            continue
        match = _IDLE.fullmatch(line)
        if not match:
            return False
        name, labels = match.groups()
        if name == _WAITING + "_by_reason":
            continue
        if labels in series[name]:
            return False
        series[name].add(labels)
    return bool(series[_RUNNING]) and series[_RUNNING] == series[_WAITING]


class VLLMBackend:
    """Warm a known prefix on the engine that will receive the user's next request."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 3.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A model name is required")
        if type(timeout) not in (int, float) or not 0 < timeout <= 60:
            raise ValueError("Timeout must be positive and at most 60 seconds")
        headers = {"Accept-Encoding": "identity"}
        if api_key is not None:
            if not isinstance(api_key, str) or not re.fullmatch(r"[!-~]+", api_key):
                raise ValueError("Invalid vLLM API key")
            headers["Authorization"] = f"Bearer {api_key}"
        self._model = model
        self._timeout = timeout
        self._last_cache_sample: CacheSample | None = None
        self._client = httpx.AsyncClient(
            base_url=_origin(base_url),
            headers=headers,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def origin(self) -> str:
        return str(self._client.base_url)

    async def _read(self, path: str, limit: int, payload: dict | None = None) -> bytes:
        method = "POST" if payload is not None else "GET"
        try:
            async with asyncio.timeout(self._timeout):
                async with self._client.stream(method, path, json=payload) as response:
                    if response.status_code != 200:
                        raise ValueError
                    if payload is not None:
                        media = response.headers.get("content-type", "").split(";", 1)[0].strip()
                        if media.lower() != "application/json":
                            raise ValueError
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise ValueError
                    size = response.headers.get("content-length")
                    if size is not None and not 0 <= int(size) <= limit:
                        raise ValueError
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > limit:
                            raise ValueError
                        body.extend(chunk)
                    if size is not None and len(body) != int(size):
                        raise ValueError
                    return bytes(body)
        except Exception:
            # Never include a response, serialized prompt, credentials or URL in errors.
            raise RuntimeError("vLLM request failed") from None

    async def warm(self, token_ids: tuple[int, ...], *, cache_salt: str) -> None:
        if not isinstance(cache_salt, str) or not cache_salt.strip():
            raise ValueError("A nonempty cache salt is required")
        if (
            not isinstance(token_ids, tuple)
            or not token_ids
            or any(type(token) is not int or not 0 <= token < 2**31 for token in token_ids)
        ):
            raise ValueError("Expected a nonempty tuple of token IDs")
        # A distinct suffix leaves the final full history block eligible for reuse.
        payload = {
            "model": self._model,
            "cache_salt": cache_salt,
            "prompt": [*token_ids, 0],
            "add_special_tokens": False,
            "temperature": 0,
            "max_tokens": 1,
            "stream": False,
            "n": 1,
        }
        body = await self._read("/v1/completions", 64 * 1024, payload)
        try:
            result = json.loads(body)
            (choice,) = result["choices"]
            usage = result["usage"]
            if (
                "error" in result
                or type(choice["index"]) is not int
                or choice["index"] != 0
                or choice["finish_reason"] not in ("length", "stop")
                or choice.get("prompt_token_ids") not in (None, payload["prompt"])
                or type(usage["prompt_tokens"]) is not int
                or usage["prompt_tokens"] != len(token_ids) + 1
                or type(usage["completion_tokens"]) is not int
                or usage["completion_tokens"] != 1
                or usage.get("total_tokens", len(token_ids) + 2) != len(token_ids) + 2
            ):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError, AttributeError):
            raise RuntimeError("Invalid vLLM completion") from None

    async def _metrics(self) -> str:
        try:
            return (await self._read("/metrics", 2 * 1024**2)).decode()
        except (RuntimeError, UnicodeError):
            return ""

    async def cache_sample(self) -> CacheSample | None:
        """Read a turnover baseline, even if the worker has active requests."""
        return _cache_sample(await self._metrics(), self._model)

    @property
    def last_cache_sample(self) -> CacheSample | None:
        """Sample from the latest load check, if its metrics were usable."""
        return self._last_cache_sample

    async def busy(self) -> bool:
        """Skip speculation unless every running and waiting gauge is present and zero."""
        self._last_cache_sample = None
        text = await self._metrics()
        self._last_cache_sample = _cache_sample(text, self._model)
        return not _idle(text)

    async def healthy(self) -> bool:
        try:
            return not (await self._read("/health", 1024)).strip()
        except RuntimeError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
