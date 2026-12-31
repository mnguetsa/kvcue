"""Tenant-scoped HTTP API for trusted applications. Install the server extra."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from hashlib import sha256
from hmac import compare_digest
from http import HTTPStatus
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from .core import KVCue
from .prometheus import render_metrics

_MAX_BODY = 1024 * 1024
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_BEARER = re.compile(r"[a-zA-Z0-9._~+/-]+=*")
_HEADERS = {"Cache-Control": "no-store"}


def _error(status: int) -> JSONResponse:
    headers = _HEADERS
    if status == 401:
        headers = {**headers, "WWW-Authenticate": "Bearer"}
    return JSONResponse({"error": HTTPStatus(status).phrase}, status_code=status, headers=headers)


def _credentials(credentials: dict[str, str]) -> list[tuple[bytes, str]]:
    if not isinstance(credentials, dict) or not credentials:
        raise ValueError("Configure at least one application credential")
    entries = []
    for token, tenant in credentials.items():
        if not isinstance(token, str) or len(token) < 32 or not _BEARER.fullmatch(token):
            raise ValueError("Expected a bearer token of at least 32 ASCII characters")
        if not isinstance(tenant, str) or not _NAME.fullmatch(tenant):
            raise ValueError("Invalid tenant name")
        entries.append((sha256(token.encode("ascii")).digest(), tenant))
    return entries


def _authenticate(request: Request, entries: list[tuple[bytes, str]]) -> str | None:
    values = request.headers.getlist("authorization")
    if len(values) != 1:
        return None
    scheme, _, token = values[0].partition(" ")
    if scheme.lower() != "bearer" or not _BEARER.fullmatch(token):
        return None
    # Compare fixed-size values and scan all configured keys, including after a match.
    supplied = sha256(token.encode("ascii")).digest()
    tenant = None
    for secret, name in entries:
        if compare_digest(supplied, secret):
            tenant = name
    return tenant


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError
    return fields


async def _body(request: Request) -> dict[str, Any]:
    types = request.headers.getlist("content-type")
    if len(types) != 1 or types[0].partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(415)
    lengths = request.headers.getlist("content-length")
    declared = None
    if lengths:
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0]):
            raise ValueError
        declared = int(lengths[0])
        if declared > _MAX_BODY:
            raise HTTPException(413)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_BODY:
            raise HTTPException(413)
        body.extend(chunk)
    if declared is not None and len(body) != declared:
        raise ValueError
    fields = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(fields, dict):
        raise ValueError
    return fields


def _handle(data: dict[str, Any]) -> str:
    handle = data.get("handle")
    if not isinstance(handle, str) or not re.fullmatch(r"[\x21-\x7e]{1,128}", handle):
        raise ValueError
    return handle


def create_app(
    cue: KVCue, credentials: dict[str, str], *, metrics_token: str | None = None
) -> Starlette:
    """Bind each application token to its tenant. The app owns cue until shutdown."""
    entries = _credentials(credentials)

    @asynccontextmanager
    async def lifespan(app: Starlette):
        try:
            await cue.start()
            yield
        finally:
            try:
                await cue.aclose()
            except Exception:
                raise RuntimeError("Service shutdown failed") from None

    async def health(request: Request) -> Response:
        return PlainTextResponse("ok", headers=_HEADERS)

    async def ready(request: Request) -> Response:
        try:
            if await cue.healthy():
                return PlainTextResponse("ok", headers=_HEADERS)
        except Exception:
            pass
        return PlainTextResponse("unavailable", status_code=503, headers=_HEADERS)

    def protected(
        action: Callable[[str, dict[str, Any]], Response],
    ) -> Callable[[Request], Awaitable[Response]]:
        async def endpoint(request: Request) -> Response:
            tenant = _authenticate(request, entries)
            if tenant is None:
                return _error(401)
            if request.scope.get("query_string"):
                return _error(400)
            try:
                data = await _body(request) if request.method == "POST" else {}
                return action(tenant, data)
            except HTTPException as exc:
                return _error(exc.status_code)
            except (ValueError, RecursionError):
                return _error(400)
            except (OverflowError, RuntimeError):
                return _error(503)
            except Exception:
                # Exceptions from a backend may contain credentials, tokens or identifiers.
                return _error(500)

        return endpoint

    @protected
    def register(tenant: str, data: dict[str, Any]) -> Response:
        if data.keys() - {"token_ids", "worker"}:
            raise ValueError
        ids = data.get("token_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError
        if any(type(i) is not int or not 0 <= i < 2**31 for i in ids):
            raise ValueError
        worker = data.get("worker")
        if "worker" in data and (not isinstance(worker, str) or not _NAME.fullmatch(worker)):
            raise ValueError
        handle = cue.register(tenant, ids, worker=worker)
        result = {"handle": handle, "cache_salt": cue.cache_salt(tenant)}
        return JSONResponse(result, status_code=201, headers=_HEADERS)

    @protected
    def hint(tenant: str, data: dict[str, Any]) -> Response:
        if data.keys() - {"handle", "event", "cached_tokens", "lead_ms"}:
            raise ValueError
        event = data.get("event", "typing")
        if not isinstance(event, str) or not _NAME.fullmatch(event):
            raise ValueError
        cached = data.get("cached_tokens")
        if "cached_tokens" in data and (type(cached) is not int or cached < 0):
            raise ValueError
        lead = data.get("lead_ms", 1000)
        if type(lead) is not int or not 1 <= lead <= 60000:
            raise ValueError
        decision = cue.hint(tenant, _handle(data), event=event, cached_tokens=cached, lead_ms=lead)
        return JSONResponse({"decision": decision}, headers=_HEADERS)

    @protected
    def placement(tenant: str, data: dict[str, Any]) -> Response:
        if set(data) != {"handle"}:
            raise ValueError
        suggestion = cue.placement(tenant, _handle(data))
        if suggestion is None:
            return Response(status_code=204, headers=_HEADERS)
        return JSONResponse(suggestion, headers=_HEADERS)

    def remove(action: Callable[[str, str], None]):
        @protected
        def endpoint(tenant: str, data: dict[str, Any]) -> Response:
            if data.keys() != {"handle"}:
                raise ValueError
            action(tenant, _handle(data))
            return Response(status_code=204, headers=_HEADERS)

        return endpoint

    @protected
    def metrics(tenant: str, data: dict[str, Any]) -> Response:
        counters = cue.metrics(tenant)
        if any(type(n) is not int for n in counters.values()):
            return _error(500)
        return JSONResponse(counters, headers=_HEADERS)

    app = Starlette(
        lifespan=lifespan,
        routes=[
            Route("/healthz", health),
            Route("/readyz", ready),
            Route("/v1/prefixes", register, methods=["POST"]),
            Route("/v1/hints", hint, methods=["POST"]),
            Route("/v1/placement", placement, methods=["POST"]),
            Route("/v1/cancel", remove(cue.cancel), methods=["POST"]),
            Route("/v1/forget", remove(cue.forget), methods=["POST"]),
            Route("/v1/metrics", metrics),
        ],
    )
    app.router.redirect_slashes = False
    if metrics_token is not None:
        if not isinstance(metrics_token, str) or metrics_token in credentials:
            raise ValueError("use a separate credential for Prometheus")
        scrape_keys = _credentials({metrics_token: "prometheus"})

        async def scrape(request: Request) -> Response:
            if _authenticate(request, scrape_keys) is None:
                return _error(401)
            if request.scope.get("query_string"):
                return _error(400)
            try:
                body = render_metrics(cue.settings.mode, cue.aggregate_metrics())
            except Exception:
                return _error(500)
            return Response(
                body, media_type="text/plain; version=0.0.4; charset=utf-8", headers=_HEADERS
            )

        app.router.routes.append(Route("/metrics", scrape, methods=["GET"]))
    return app
