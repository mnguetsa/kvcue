"""One direct vLLM origin. A successful warm-up is not evidence of a cache hit."""

import asyncio
import json
import re
from urllib.parse import urlsplit

import httpx

_RUNNING = "vllm:num_requests_running"
_WAITING = "vllm:num_requests_waiting"
# vLLM exports both gauges with identical labels. Any unknown value means busy.
_LABEL = r'[a-zA-Z_]\w*="(?:[^"\\]|\\.)*"'
_IDLE = re.compile(
    rf"({_RUNNING}|{_WAITING}(?:_by_reason)?)"
    rf"(\{{(?:{_LABEL}(?:,{_LABEL})*)?\}})?\s+0(?:\.0+)?(?:\s+\d+)?"
)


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


def _idle(body: bytes) -> bool:
    series = {_RUNNING: set(), _WAITING: set()}
    for line in body.decode().splitlines():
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

    async def busy(self) -> bool:
        """Skip speculation unless every running and waiting gauge is present and zero."""
        try:
            return not _idle(await self._read("/metrics", 2 * 1024**2))
        except (RuntimeError, UnicodeError):
            return True

    async def healthy(self) -> bool:
        try:
            return not (await self._read("/health", 1024)).strip()
        except RuntimeError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
