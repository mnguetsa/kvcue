"""Exercise the MP client without starting a server or using real prompts."""

import json
from threading import Event
from unittest.mock import MagicMock, Mock

import pytest

from kvcue.serving import lmcache
from kvcue.serving.lmcache import LMCache, LMCacheError

URL = "http://localhost:8080/"
PATH = "/cache/prefetches"
SUBMITTED = {"status": "submitted", "chunks": 2, "request_id": "job1"}
DONE = {"status": "completed", "found_keys": 1, "total_keys": 2}


def response(status, data):
    reply = MagicMock(status=status, length=0)
    reply.__enter__.return_value = reply
    reply.read.return_value = data if isinstance(data, bytes) else json.dumps(data).encode()
    return reply


@pytest.fixture
def conn(monkeypatch):
    connection = Mock()
    monkeypatch.setattr(lmcache, "HTTPConnection", Mock(return_value=connection))
    return connection


def test_check_validates_fastapi_token_schema(conn):
    schema = {"$ref": "#/components/schemas/PrefetchRequest"}
    fields = {
        "model_name": {"type": "string"},
        "world_size": {"type": "integer"},
        "token_ids": {"type": "array", "items": {"type": "integer"}},
        "cache_salt": {"type": "string"},
    }
    doc = {
        "paths": {
            PATH: {
                "post": {
                    "responses": {"202": {}},
                    "requestBody": {"content": {"application/json": {"schema": schema}}},
                }
            },
            PATH + "/{request_id}": {"get": {"responses": {"200": {}}}},
        },
        "components": {"schemas": {"PrefetchRequest": {"properties": fields}}},
    }
    conn.getresponse.return_value = response(200, doc)
    LMCache(URL).check()
    assert conn.request.call_args.args[:2] == ("GET", "/openapi.json")
    with pytest.raises(LMCacheError, match="Incompatible"):
        LMCache(URL, revision="v1").check()
    fields["tags"] = {"type": "object"}
    conn.getresponse.return_value = response(200, doc)
    LMCache(URL, revision="v1").check()
    del fields["cache_salt"]
    for bad in (doc, {"paths": {}}, {"paths": []}):
        conn.getresponse.return_value = response(200, bad)
        with pytest.raises(LMCacheError, match="Incompatible"):
            LMCache(URL).check()


def test_revision_is_a_separate_cache_key_component(conn):
    conn.getresponse.return_value = response(202, {"status": "noop", "chunks": 0})
    LMCache(URL, revision="abc").prefetch("model-x", [101], "A")
    body = json.loads(conn.request.call_args.args[2])
    assert body["tags"] == {"revision": "abc"}
    assert body["cache_salt"] == "A"
    with pytest.raises(LMCacheError, match="revision"):
        LMCache(URL, revision=" ")


@pytest.mark.parametrize("salt", ["", "tenant-b"])
def test_poll_until_consumed_once_and_return_only_counts(conn, salt):
    conn.getresponse.side_effect = [
        response(202, SUBMITTED),
        response(200, {"status": "pending", "request_id": "job1"}),
        response(200, {**DONE, "request_id": "job1", "extra": "sensitive"}),
    ]
    assert LMCache(URL).prefetch("model-x", [101, 2], salt) == DONE
    submit, pending, complete = conn.request.call_args_list
    assert submit.args[:2] == ("POST", PATH)
    assert json.loads(submit.args[2]) == {
        "model_name": "model-x",
        "world_size": 1,
        "token_ids": [101, 2],
        "cache_salt": salt,
    }
    assert pending == complete
    assert pending.args[:2] == ("GET", PATH + "/job1")


def test_noop_does_not_poll_and_is_distinct_from_zero_loaded_keys(conn):
    conn.getresponse.side_effect = [
        response(202, {"status": "noop", "chunks": 0}),
        response(202, SUBMITTED),
        response(200, {"status": "completed", "found_keys": 0, "total_keys": 0}),
    ]
    for status in ("noop", "completed"):
        result = LMCache(URL).prefetch("model", [101], "")
        assert result == {"status": status, "found_keys": 0, "total_keys": 0}


@pytest.mark.parametrize(
    "bad",
    [[], b"not-json", {}, {"status": "noop", "chunks": 1}, {**SUBMITTED, "request_id": "../x"}],
)
def test_invalid_submission_is_never_polled(conn, bad):
    conn.getresponse.return_value = response(202, bad)
    with pytest.raises(LMCacheError):
        LMCache(URL).prefetch("model", [101], "")
    assert conn.request.call_count == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "failed"},
        {"status": "completed"},
        {**DONE, "request_id": "different"},
        {**DONE, "found_keys": -1},
        {**DONE, "found_keys": True},
        {**DONE, "found_keys": 3},
        {**DONE, "total_keys": "2"},
    ],
)
def test_invalid_completion_is_never_retried(conn, bad):
    conn.getresponse.side_effect = [response(202, SUBMITTED), response(200, bad)]
    with pytest.raises(LMCacheError):
        LMCache(URL).prefetch("model", [101], "")
    assert conn.request.call_count == 2


@pytest.mark.parametrize("status", [307, 401, 404, 503])
def test_http_errors_do_not_leak_server_body_or_redirect(conn, status):
    conn.getresponse.return_value = response(status, {"detail": "tenant-b 1234567"})
    with pytest.raises(LMCacheError, match=f"HTTP {status}") as error:
        LMCache(URL).prefetch("model", [1234567], "tenant-b")
    assert "1234567" not in str(error.value) and "tenant-b" not in str(error.value)
    assert conn.request.call_count == 1


def test_pending_polls_share_submission_deadline(conn, monkeypatch):
    clock = Mock()
    clock.monotonic.return_value = 0
    monkeypatch.setattr(lmcache, "time", clock)

    def exchange():
        clock.monotonic.return_value += 0.4
        if conn.request.call_count == 1:
            return response(202, SUBMITTED)
        return response(200, {"status": "pending"})

    conn.getresponse.side_effect = exchange
    with pytest.raises(LMCacheError, match="timed out"):
        LMCache(URL, timeout=1).prefetch("model", [101], "")
    assert conn.request.call_count == 3


def test_slow_trickle_interrupted_at_deadline(conn):
    release = Event()
    conn.sock.shutdown.side_effect = lambda mode: release.set()
    conn.getresponse.return_value = response(202, SUBMITTED)
    conn.getresponse.return_value.read.side_effect = lambda size: release.wait(1)
    with pytest.raises(LMCacheError, match="timed out"):
        LMCache(URL, timeout=0.02).prefetch("model", [101], "")
    assert release.is_set()
    assert conn.request.call_count == 1


@pytest.mark.parametrize("url", ["http://host", "http://user@localhost", URL + "?a=1"])
def test_nonlocal_or_credentialed_url_rejected(url):
    with pytest.raises(LMCacheError):
        LMCache(url)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout(timeout):
    with pytest.raises(LMCacheError):
        LMCache(URL, timeout)
