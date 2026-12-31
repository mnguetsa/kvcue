"""ASGI tests with no network or model dependency."""

import asyncio
from unittest.mock import Mock

import httpx
import pytest

from kvcue.core import Backend, KVCue, Settings
from kvcue.server import create_app

_TOKEN = "private-application-token-alpha-012345"
_OTHER = "private-application-token-beta-012345"
_KEYS = {_TOKEN: "alpha", _OTHER: "beta"}
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}
_JSON = {**_AUTH, "Content-Type": "application/json"}


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def cue():
    return Mock(spec=KVCue)


@pytest.fixture
def call(cue):
    app = create_app(cue, _KEYS)

    async def send(method, path, **kwargs):
        async with client(app) as session:
            return await session.request(method, path, **kwargs)

    return lambda *args, **kwargs: asyncio.run(send(*args, **kwargs))


@pytest.mark.parametrize(
    "keys",
    [
        {},
        {"x" * 31: "tenant"},
        {"ä" * 32: "tenant"},
        {_TOKEN + " ": "tenant"},
        {_TOKEN: ""},
        {_TOKEN: "someone/else"},
        {_TOKEN: "x" * 65},
    ],
)
def test_invalid_config_never_echoes_credentials(cue, keys):
    with pytest.raises(ValueError) as error:
        create_app(cue, keys)
    assert _TOKEN not in str(error.value)


def test_liveness_readiness_and_shutdown(cue):
    cue.healthy.side_effect = [True, False, RuntimeError(_TOKEN)]

    async def run():
        app = create_app(cue, _KEYS)
        async with app.router.lifespan_context(app), client(app) as session:
            assert (await session.get("/healthz")).text == "ok"
            cue.healthy.assert_not_called()
            for status in (200, 503, 503):
                result = await session.get("/readyz")
                assert result.status_code == status
                assert _TOKEN not in result.text
        cue.start.assert_awaited_once_with()
        cue.aclose.assert_awaited_once_with()

    asyncio.run(run())


def test_shutdown_redacts_backend_exceptions(cue):
    cue.aclose.side_effect = RuntimeError(_TOKEN)

    async def run():
        app = create_app(cue, _KEYS)
        async with app.router.lifespan_context(app):
            pass

    with pytest.raises(RuntimeError, match="^Service shutdown failed$"):
        asyncio.run(run())


def test_authentication_precedes_parsing_and_metrics(cue, call):
    for path in ("prefixes", "hints", "placement", "cancel", "forget"):
        result = call("POST", f"/v1/{path}", content="not JSON")
        assert result.status_code == 401
        assert result.headers["www-authenticate"] == "Bearer"
    for headers in (
        {},
        {"Authorization": f"Basic {_TOKEN}"},
        {"Authorization": f"Bearer {_TOKEN}x"},
        [("Authorization", f"Bearer {_TOKEN}"), ("Authorization", f"Bearer {_OTHER}")],
    ):
        result = call("GET", "/v1/metrics", headers=headers)
        assert result.status_code == 401
        assert _TOKEN not in result.text
    assert not cue.mock_calls


def test_registration_contract(cue, call):
    cue.register.return_value = "opaque"
    cue.cache_salt.return_value = "private-salt"
    ids = list(range(16))
    for options in ({}, {"worker": "worker_2"}):
        result = call("POST", "/v1/prefixes", headers=_AUTH, json={"token_ids": ids, **options})
        assert result.status_code == 201
        assert result.json() == {"handle": "opaque", "cache_salt": "private-salt"}
        assert result.headers["cache-control"] == "no-store"
        cue.register.assert_called_with("alpha", ids, worker=options.get("worker"))
        cue.cache_salt.assert_called_with("alpha")


def test_hint_stays_on_the_registered_worker():
    async def run():
        a, b = Mock(spec=Backend), Mock(spec=Backend)
        a.busy.return_value = True
        b.busy.return_value = False
        cue = KVCue({"worker_a": a, "worker_b": b}, settings=Settings(mode="smart"))
        app = create_app(cue, _KEYS)
        async with app.router.lifespan_context(app), client(app) as session:
            history = {"token_ids": [42] * 7680}
            missing = await session.post("/v1/prefixes", headers=_AUTH, json=history)
            assert missing.status_code == 400  # No worker named "default".

            async def submit(worker):
                response = await session.post(
                    "/v1/prefixes", headers=_AUTH, json={**history, "worker": worker}
                )
                prefix = response.raise_for_status().json()
                hint = {"handle": prefix["handle"], "cached_tokens": 0}
                result = await session.post("/v1/hints", headers=_AUTH, json=hint)
                assert result.json() == {"decision": "queued"}
                await cue.drain()
                return prefix["cache_salt"]

            await submit("worker_a")
            assert cue.metrics("alpha")["busy"] == 1
            a.warm.assert_not_awaited()
            b.busy.assert_not_awaited()
            b.warm.assert_not_awaited()
            salt = await submit("worker_b")
            b.warm.assert_awaited_once_with(tuple(history["token_ids"]), cache_salt=salt)

    asyncio.run(run())


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"cached_tokens": 0},
        {"event": "tool_started-2", "lead_ms": 1},
        {"event": "A" * 64, "lead_ms": 60000, "cached_tokens": 128},
    ],
)
def test_hint_contract(cue, call, options):
    cue.hint.return_value = "queued"
    body = {"handle": "opaque", **options}
    result = call("POST", "/v1/hints", headers=_AUTH, json=body)
    assert result.status_code == 200 and result.json() == {"decision": "queued"}
    cue.hint.assert_called_once_with(
        "alpha",
        "opaque",
        event=options.get("event", "typing"),
        cached_tokens=options.get("cached_tokens"),
        lead_ms=options.get("lead_ms", 1000),
    )


def test_tenant_isolation_and_idempotent_cleanup():
    async def run():
        backend = Mock(spec=Backend)
        app = create_app(KVCue({"default": backend}), _KEYS)
        async with app.router.lifespan_context(app), client(app) as session:
            other = {"Authorization": f"Bearer {_OTHER}"}
            body = {"token_ids": list(range(16))}
            created = await session.post("/v1/prefixes", headers=_AUTH, json=body)
            ref = {"handle": created.json()["handle"]}
            hint = {**ref, "cached_tokens": 0}
            foreign = await session.post("/v1/hints", headers=other, json=ref)
            assert foreign.json() == {"decision": "unknown"}
            for headers in (other, _AUTH):
                metrics = await session.get("/v1/metrics", headers=headers)
                assert metrics.json()["handles"] == (1 if headers == _AUTH else 0)
                assert all(type(count) is int for count in metrics.json().values())
                for action in ("cancel", "cancel", "forget", "forget"):
                    result = await session.post(f"/v1/{action}", headers=headers, json=ref)
                    assert result.status_code == 204 and not result.content
            forgotten = await session.post("/v1/hints", headers=_AUTH, json=hint)
            assert forgotten.json() == {"decision": "unknown"}
        backend.aclose.assert_awaited_once_with()

    asyncio.run(run())


@pytest.mark.parametrize(
    "path,body",
    [
        ("prefixes", {"token_ids": [False]}),
        ("prefixes", {"token_ids": [2**31]}),
        ("prefixes", {"token_ids": [1.0]}),
        ("prefixes", {"token_ids": []}),
        ("prefixes", {"token_ids": [1], "worker": "../worker"}),
        ("prefixes", {"token_ids": [1], "tenant": "beta"}),
        ("hints", {}),
        ("hints", {"handle": "h", "event": ""}),
        ("hints", {"handle": "h", "event": None}),
        ("hints", {"handle": "h", "event": "x" * 65}),
        ("hints", {"handle": "h", "event": "a/b"}),
        ("hints", {"handle": "h", "event": "private text"}),
        ("hints", {"handle": "h", _TOKEN: "sensitive"}),
        ("hints", {"handle": "h", "cached_tokens": None}),
        ("hints", {"handle": "h", "cached_tokens": -1}),
        ("hints", {"handle": "h", "cached_tokens": True}),
        ("hints", {"handle": "h", "lead_ms": 0}),
        ("hints", {"handle": "h", "lead_ms": 60001}),
        ("hints", {"handle": "h", "cached_tokens": 0, "lead_ms": False}),
        ("hints", {"handle": "h", "cached_tokens": 0, "draft": "secret"}),
        ("placement", {}),
        ("placement", {"handle": ""}),
        ("placement", {"handle": "h", "tenant": "beta"}),
        ("placement", {"handle": "h", "worker": "other"}),
        ("cancel", {"handle": ""}),
        ("forget", {"handle": "h", "worker": "unknown"}),
    ],
)
def test_strict_request_fields(call, cue, path, body):
    result = call("POST", f"/v1/{path}", headers=_AUTH, json=body)
    assert result.status_code == 400
    assert result.json() == {"error": "Bad Request"}
    assert not cue.mock_calls


def test_json_only_and_bounded_streaming(call, cue):
    response = call("POST", "/v1/cancel", headers=_AUTH, content='{"handle":"h"}')
    assert response.status_code == 415
    for invalid in (b'{"handle":"a","handle":"b"}', b"[]", b"{", b"\xff", b"[" * 2000):
        response = call("POST", "/v1/cancel", headers=_JSON, content=invalid)
        assert response.status_code == 400

    async def chunks():
        for _ in range(16):
            yield b" " * 65536
        yield b" "
        pytest.fail("the server read past the body limit")

    for headers in (
        _JSON,
        {**_JSON, "Content-Length": "1"},
        {**_JSON, "Content-Length": "1048577"},
    ):
        result = call("POST", "/v1/cancel", headers=headers, content=chunks())
        assert result.status_code == 413
    assert not cue.mock_calls


def test_handles_stay_out_of_urls(cue, call):
    for url, status in (
        ("/v1/metrics?tenant=beta", 400),
        ("/v1/metrics/", 404),
        ("/v1/forget/opaque", 404),
        ("/v1/forget", 405),
    ):
        response = call("GET", url, headers=_AUTH)
        assert response.status_code == status
        assert "location" not in response.headers
    assert not cue.mock_calls


def test_metrics_fail_closed_on_unexpected_detail(cue, call):
    cue.metrics.return_value = {"handles": 1, "detail": [_TOKEN]}
    response = call("GET", "/v1/metrics", headers=_AUTH)
    assert response.status_code == 500
    assert _TOKEN not in response.text


def test_prometheus_is_opt_in_and_requires_a_dedicated_token(cue, call):
    assert call("GET", "/metrics", headers=_AUTH).status_code == 404
    with pytest.raises(ValueError, match="separate"):
        create_app(cue, _KEYS, metrics_token=_OTHER)
    with pytest.raises(ValueError, match="bearer"):
        create_app(cue, _KEYS, metrics_token="too-short")
    assert not cue.mock_calls


def test_read_only_scrape_aggregates_without_identifiers():
    async def run():
        token = "private-prometheus-token-" * 2
        scrape = {"Authorization": f"Bearer {token}"}
        worker = Mock(spec=Backend)
        worker.busy.return_value = False
        cue = KVCue({"private_worker": worker})
        app = create_app(cue, _KEYS, metrics_token=token)
        async with app.router.lifespan_context(app), client(app) as session:
            for headers in ({}, _AUTH, [*scrape.items(), *_AUTH.items()]):
                assert (await session.get("/metrics", headers=headers)).status_code == 401
            assert (await session.get("/metrics?tenant=alpha", headers=scrape)).status_code == 400
            assert (await session.get("/v1/metrics", headers=scrape)).status_code == 401
            assert (await session.post("/v1/hints", headers=scrape, json={})).status_code == 401
            first = await session.get("/metrics", headers=scrape)
            assert 'kvcue_hints_total{mode="shadow"} 0' in first.text
            a = cue.register("alpha", [123456] * 4096, "private_worker")
            b = cue.register("beta", [123456] * 16, "private_worker")
            assert cue.hint("alpha", a, cached_tokens=0) == "queued"
            assert cue.hint("beta", b, cached_tokens=0) == "short_history"
            await cue.drain()
            result = await session.get("/metrics", headers=scrape)
            assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
            assert result.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
            assert 'kvcue_decisions_total{mode="shadow",decision="would_warm"} 1' in result.text
            assert 'kvcue_decisions_total{mode="shadow",decision="short_history"} 1' in result.text
            assert 'kvcue_hints_total{mode="shadow"} 2' in result.text
            for private in (*_KEYS, *_KEYS.values(), token, a, b, "private_worker", "123456"):
                assert private not in result.text
            own = (await session.get("/v1/metrics", headers=_AUTH)).json()
            assert own["hints"] == 1 and "short_history" not in own
            worker.warm.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize(
    "error,status", [(ValueError, 400), (OverflowError, 503), (RuntimeError, 503), (OSError, 500)]
)
def test_untrusted_errors_are_redacted(cue, call, caplog, error, status):
    cue.register.side_effect = error(f"{_TOKEN} opaque 123456")
    result = call("POST", "/v1/prefixes", headers=_AUTH, json={"token_ids": [123456] * 16})
    assert result.status_code == status
    for value in (_TOKEN, "opaque", "123456"):
        assert value not in result.text
        assert value not in caplog.text
