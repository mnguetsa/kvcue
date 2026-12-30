"""Dynamo 1.8 OpenAI completions on a dedicated, local, aggregated vLLM frontend."""

import json
import socket
import time
from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPException, HTTPResponse
from threading import TIMEOUT_MAX, Timer
from urllib.parse import urlsplit
from uuid import uuid4

_MAX_BODY = 16 * 1024**2
_MAX_LINE = 2 * 1024**2


class DynamoError(RuntimeError):
    """Fixed messages only. Responses, prompts, salts and completions stay out of logs."""


def _worker(value) -> str:
    if type(value) not in (int, str) or (type(value) is int and not 0 <= value < 2**64):
        raise DynamoError("Expected a numeric Dynamo worker ID")
    digits = str(value)
    if not (
        1 <= len(digits) <= 20 and digits.isascii() and digits.isdigit() and int(digits) < 2**64
    ):
        raise DynamoError("Expected a numeric Dynamo worker ID")
    return str(int(digits))


def _tokens(value) -> bool:
    return isinstance(value, list) and all(type(t) is int and 0 <= t < 2**32 for t in value)


def _events(response: HTTPResponse):
    """Yield complete SSE data events. Comments and empty heartbeats have no token time."""
    remaining = _MAX_BODY
    parts = []
    while True:
        line = response.readline(_MAX_LINE + 1)
        if not line:
            raise DynamoError("Dynamo stream ended before DONE")
        remaining -= len(line)
        if remaining < 0 or len(line) > _MAX_LINE:
            raise DynamoError("Dynamo stream exceeded the size limit")
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            parts.append(line[5:].lstrip(b" "))
        elif line.startswith(b"event:") and line[6:].strip() == b"error":
            raise DynamoError("Dynamo reported a stream error")
        elif not line and parts:
            data = b"\n".join(parts)
            parts.clear()
            if data.strip() == b"[DONE]":
                return
            if data.strip():
                yield data, time.perf_counter()


def _observe(response, start, tokens, max_tokens, pinned):
    first = source = cached = output = None
    phases = {}
    verified = finished = False
    emitted = 0
    for data, received in _events(response):
        event = json.loads(data)
        if not isinstance(event, dict) or event.get("error") is not None:
            raise DynamoError("Dynamo reported a stream error")
        ext = event.get("nvext") or {}
        ids = ext.get("worker_id") or {}
        for phase in ("prefill_worker_id", "decode_worker_id"):
            if ids.get(phase) is not None:
                current = _worker(ids[phase])
                if phases.setdefault(phase, current) != current:
                    raise DynamoError("Dynamo worker changed during the stream")
        if (prompt := ext.get("prompt_token_ids")) is not None:
            if not _tokens(prompt) or prompt != tokens:
                raise DynamoError("Dynamo changed the supplied token sequence")
            verified = True
        delta = ext.get("completion_token_ids")
        if delta is not None:
            if not _tokens(delta):
                raise DynamoError("Invalid Dynamo completion token metadata")
            emitted += len(delta)
            if delta and first is None:
                first, source = received, "completion_token_ids"

        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise DynamoError("Expected a single Dynamo completion")
            text = choice.get("text")
            if text is not None and not isinstance(text, str):
                raise DynamoError("Invalid Dynamo completion")
            if text and first is None:
                first, source = received, "text"
            if (reason := choice.get("finish_reason")) is not None:
                if reason not in ("stop", "length"):
                    raise DynamoError("Dynamo failed to finish generation")
                finished = True

        usage = event.get("usage") or {}
        if (length := usage.get("prompt_tokens")) is not None:
            if type(length) is not int or length != len(tokens):
                raise DynamoError("Dynamo reported a different prompt length")
        details = usage.get("prompt_tokens_details") or {}
        if (count := details.get("cached_tokens")) is not None:
            if type(count) is not int or not 0 <= count <= len(tokens):
                raise DynamoError("Invalid Dynamo cache count")
            cached = count
        if (count := usage.get("completion_tokens")) is not None:
            if type(count) is not int or not 0 <= count <= max_tokens:
                raise DynamoError("Invalid Dynamo output count")
            output = count

    if first is None or not finished or emitted > max_tokens or output == 0:
        raise DynamoError("Dynamo returned an incomplete generation")
    prefill, decode = phases.get("prefill_worker_id"), phases.get("decode_worker_id")
    if prefill and decode and prefill != decode:
        raise DynamoError("This experiment requires aggregated Dynamo workers")
    worker = prefill or decode
    if pinned is not None and worker != pinned:
        raise DynamoError("Dynamo did not confirm the requested worker")
    return {
        "ttft_ms": (first - start) * 1000,
        "ttft_source": source,
        "e2e_ms": (time.perf_counter() - start) * 1000,
        "worker": worker,
        "prefill_worker": prefill,
        "decode_worker": decode,
        "prompt_verified": verified,
        # Aggregate cache accounting cannot identify a worker's storage tier or publisher.
        "cached_tokens": cached,
        "output_tokens": output if output is not None else (emitted or None),
    }


def _interrupt(sock: socket.socket):
    with suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


class Dynamo:
    """One direct connection per request. No proxies, redirects, retries or text conversion."""

    def __init__(self, url: str, timeout: float = 60.0):
        try:
            address = urlsplit(url)
            self.host = address.hostname
            self.port = address.port
        except (ValueError, TypeError, AttributeError):
            raise DynamoError("Invalid Dynamo endpoint") from None
        if (
            address.scheme != "http"
            or self.host not in ("localhost", "127.0.0.1", "::1")
            or address.username is not None
            or self.port == 0
            or address.query
            or address.fragment
            or address.path.rstrip("/") not in ("", "/v1")
        ):
            raise DynamoError("Use a loopback HTTP Dynamo frontend or a local port forward")
        if type(timeout) not in (int, float) or not 0 < timeout <= TIMEOUT_MAX:
            raise DynamoError("Expected a finite positive Dynamo timeout")
        # Resolve the localhost alias without an external DNS lookup.
        if self.host == "localhost":
            self.host = "127.0.0.1"
        self.timeout = timeout

    @contextmanager
    def _request(self, method, path, headers, body=None):
        # A socket timeout alone allows a trickle of bytes to keep an SSE stream alive.
        conn = HTTPConnection(self.host, self.port, timeout=self.timeout)
        start = time.perf_counter()
        try:
            conn.connect()
            remaining = self.timeout - (time.perf_counter() - start)
            if remaining <= 0:
                raise DynamoError("Dynamo connection timed out")
            timer = Timer(remaining, _interrupt, (conn.sock,))
            timer.daemon = True
            timer.start()
            try:
                conn.request(method, path, body=body, headers=headers)
                with conn.getresponse() as response:
                    if response.status != 200:
                        raise DynamoError(f"Dynamo returned HTTP {response.status}")
                    if response.headers.get_content_type() != headers["Accept"]:
                        raise DynamoError("Unexpected Dynamo response type")
                    yield response, start
                    if time.perf_counter() - start > self.timeout:
                        raise DynamoError("Dynamo request timed out")
            finally:
                timer.cancel()
        except (HTTPException, OSError, EOFError):
            raise DynamoError("Dynamo request failed or timed out") from None
        except (AttributeError, TypeError, ValueError, RecursionError, OverflowError):
            raise DynamoError("Malformed Dynamo response") from None
        finally:
            conn.close()

    def check(self, model: str) -> None:
        """Check model discovery without generating a request or warming the cache."""
        with self._request("GET", "/v1/models", {"Accept": "application/json"}) as (response, _):
            body = response.read(_MAX_BODY + 1)
            if len(body) > _MAX_BODY or response.length:
                raise DynamoError("Oversized or incomplete Dynamo model listing")
            if not model or not any(m.get("id") == model for m in json.loads(body).get("data", [])):
                raise DynamoError("Model unavailable at the Dynamo frontend")

    def generate(
        self,
        model: str,
        tokens: list[int],
        scope: str,
        max_tokens: int,
        *,
        worker: str | None = None,
    ) -> dict:
        if not isinstance(model, str) or not model.strip() or not _tokens(tokens) or not tokens:
            raise DynamoError("Expected a model and a nonempty prompt of token IDs")
        if type(max_tokens) is not int or not 0 < max_tokens < 2**32:
            raise DynamoError("Invalid Dynamo generation length")
        if not isinstance(scope, str) or (scope and not scope.strip()):
            raise DynamoError("Invalid Dynamo cache scope")
        request_id = str(uuid4())
        headers = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "x-request-id": request_id,
        }
        if worker is not None:
            worker = _worker(worker)
            headers["x-dynamo-worker-instance-id"] = worker
        extra = {"extra_fields": ["worker_id", "prompt_token_ids", "completion_token_ids"]}
        if scope:
            extra["cache_salt"] = scope
        body = json.dumps(
            {
                "model": model,
                "prompt": tokens,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "nvext": extra,
            }
        ).encode()
        with self._request("POST", "/v1/completions", headers, body) as (response, start):
            return {
                "request_id": request_id,
                **_observe(response, start, tokens, max_tokens, worker),
            }
