"""Warm a dedicated TP=1 LMCache MP node's L1 from shared L2."""

import json
import re
import socket
import time
from contextlib import suppress
from http.client import HTTPConnection, HTTPException
from threading import TIMEOUT_MAX, Timer
from urllib.parse import urlsplit

_PATH = "/cache/prefetches"
_LIMIT = 2 * 1024 * 1024  # Includes the FastAPI OpenAPI document.


class LMCacheError(RuntimeError):
    """Safe to report without disclosing prompts, salts or server error bodies."""


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise LMCacheError("LMCache timed out")
    return remaining


def _interrupt(sock: socket.socket):
    with suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


def _count(reply: dict, key: str) -> int:
    value = reply.get(key)
    if type(value) is not int or value < 0:
        raise LMCacheError(f"Invalid LMCache {key}")
    return value


class LMCache:
    """Target one MP server directly. Use an isolated, trusted experiment endpoint."""

    def __init__(self, url: str, timeout: float = 5.0, *, revision: str | None = None):
        try:
            target = urlsplit(url)
            self._host = target.hostname
            self._port = target.port
        except (ValueError, TypeError, AttributeError):
            raise LMCacheError("Invalid LMCache server URL") from None
        if (
            target.scheme != "http"
            or self._host not in ("127.0.0.1", "::1", "localhost")
            or target.username is not None
            or self._port == 0
            or target.query
            or target.fragment
            or target.path.rstrip("/")
        ):
            raise LMCacheError("Use a loopback HTTP LMCache server or a local port forward")
        if type(timeout) not in (int, float) or not 0 < timeout <= TIMEOUT_MAX:
            raise LMCacheError("Invalid LMCache timeout")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise LMCacheError("Invalid model revision")
        self._revision = revision
        if self._host == "localhost":
            self._host = "127.0.0.1"
        self._timeout = timeout

    def _request(self, deadline: float, path: str, body: dict | None = None) -> dict:
        # http.client never follows redirects or replays single-consumer polls.
        method, expected = ("POST", 202) if body else ("GET", 200)
        headers = {"Accept": "application/json"}
        if body:
            headers["Content-Type"] = "application/json"
        conn = HTTPConnection(self._host, self._port, timeout=_remaining(deadline))
        try:
            payload = json.dumps(body).encode() if body else None
            conn.connect()
            # A socket timeout alone allows trickled bytes to extend the deadline.
            timer = Timer(_remaining(deadline), _interrupt, (conn.sock,))
            timer.daemon = True
            timer.start()
            try:
                conn.request(method, path, payload, headers)
                with conn.getresponse() as response:
                    if response.status != expected:
                        raise LMCacheError(f"LMCache {method} returned HTTP {response.status}")
                    raw = response.read(_LIMIT + 1)
                    _remaining(deadline)
                    if len(raw) > _LIMIT or response.length:
                        raise LMCacheError("Oversized or incomplete LMCache response")
            finally:
                timer.cancel()
            reply = json.loads(raw)
            if not isinstance(reply, dict):
                raise LMCacheError("Invalid LMCache response")
            return reply
        except (HTTPException, OSError, EOFError):
            raise LMCacheError("LMCache request failed or timed out") from None
        except (ValueError, RecursionError, OverflowError):
            raise LMCacheError("Malformed LMCache JSON") from None
        finally:
            conn.close()

    def check(self) -> None:
        """Check the advertised token-form API. A real warm still needs a registered layout."""
        api = self._request(time.monotonic() + self._timeout, "/openapi.json")
        try:
            paths = api["paths"]
            post = paths[_PATH]["post"]
            get = paths[_PATH + "/{request_id}"]["get"]
            post["responses"]["202"]
            get["responses"]["200"]
            schema = post["requestBody"]["content"]["application/json"]["schema"]
            if "$ref" in schema:
                name = schema["$ref"].removeprefix("#/components/schemas/")
                schema = api["components"]["schemas"][name]
            fields = schema["properties"]
            if (
                fields["model_name"]["type"] == fields["cache_salt"]["type"] == "string"
                and fields["world_size"]["type"] == "integer"
                and fields["token_ids"]["type"] == "array"
                and fields["token_ids"]["items"]["type"] == "integer"
                and (self._revision is None or "tags" in fields)
            ):
                return
        except (KeyError, TypeError, AttributeError):
            pass
        raise LMCacheError("Incompatible LMCache MP prefetch API")

    def prefetch(self, model: str, tokens: list[int], scope: str) -> dict:
        """Warm complete chunks with the same cache identity as the engine."""
        deadline = time.monotonic() + self._timeout
        if (
            not isinstance(model, str)
            or not model.strip()
            or not isinstance(scope, str)
            or not isinstance(tokens, list)
            or not tokens
            or any(type(i) is not int or not 0 <= i < 2**32 for i in tokens)
        ):
            raise LMCacheError("Invalid LMCache prefetch input")
        body = {"model_name": model, "world_size": 1, "token_ids": tokens, "cache_salt": scope}
        # LMCacheMPConnector automatically tags vLLM requests with the model revision.
        if self._revision is not None:
            body["tags"] = {"revision": self._revision}
        reply = self._request(deadline, _PATH, body)
        chunks = _count(reply, "chunks")
        if reply.get("status") == "noop" and chunks == 0 and "request_id" not in reply:
            return {"status": "noop", "found_keys": 0, "total_keys": 0}
        job = reply.get("request_id")
        if (
            reply.get("status") != "submitted"
            or chunks == 0
            or not isinstance(job, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", job)
        ):
            raise LMCacheError("Invalid LMCache submission")
        while True:
            reply = self._request(deadline, f"{_PATH}/{job}")
            if reply.get("request_id", job) != job:
                raise LMCacheError("Mismatched LMCache request ID")
            if reply.get("status") == "pending":
                time.sleep(min(0.005, _remaining(deadline)))
                continue
            if reply.get("status") != "completed":
                raise LMCacheError("Unexpected LMCache prefetch status")
            found = _count(reply, "found_keys")
            total = _count(reply, "total_keys")
            if found > total:
                raise LMCacheError("Inconsistent LMCache key counts")
            return {"status": "completed", "found_keys": found, "total_keys": total}
