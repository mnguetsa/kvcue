"""In-memory socket fixtures for the Dynamo v1.8 completions wire contract."""

import json
import socket
import time
from types import SimpleNamespace
from uuid import UUID

import pytest

from kvcue.serving import dynamo
from kvcue.serving.dynamo import Dynamo, DynamoError

URL = "http://localhost:8000/v1"
MODEL = "Qwen/Qwen3-0.6B"
PROMPT = [10391, 22043, 6738]
WORKER = 7587899229132254535  # Keep the full u64. No conversion via a float.
TEXT = {"choices": [{"index": 0, "text": "PRIVATE", "finish_reason": "stop"}]}
DONE = b"data: [DONE]\r\n\r\n"


def stream(*events):
    return b"".join(b"data: " + json.dumps(event).encode() + b"\r\n\r\n" for event in events) + DONE


@pytest.fixture
def serve(monkeypatch):
    # Exercise HTTPConnection and HTTPResponse, including chunk boundaries,
    # without listening on a port or making requests to a running frontend.
    client, server = socket.socketpair()
    server.settimeout(1)
    connections = []

    def connect(conn):
        connections.append(conn.host)
        assert len(connections) == 1
        conn.sock = client

    def send(body, kind="text/event-stream", status=200, *, end=True):
        server.sendall(
            f"HTTP/1.1 {status} Response\r\nContent-Type: {kind}; charset=utf-8\r\n"
            "Transfer-Encoding: chunked\r\n\r\n".encode()
        )
        for start in range(0, len(body), 41):
            piece = body[start : start + 41]
            server.sendall(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
        if end:
            server.sendall(b"0\r\n\r\n")
        return server

    monkeypatch.setattr(dynamo.HTTPConnection, "connect", connect)
    with client, server:
        yield send


def test_exact_token_input_streaming_timing_and_privacy(serve, monkeypatch, capsys):
    # Header receipt and metadata-only events precede the first generated ID.
    # This first token is invisible in text (e.g. a partial UTF-8 character).
    events = stream(
        {"choices": [{"text": "", "finish_reason": None}]},
        {"choices": [{"text": ""}], "nvext": {"completion_token_ids": [3333]}},
        {**TEXT, "nvext": {"completion_token_ids": [5555]}},
        {
            "choices": [],
            "nvext": {
                "worker_id": {"prefill_worker_id": WORKER, "decode_worker_id": str(WORKER)},
                "prompt_token_ids": PROMPT,
            },
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 2},
            },
        },
    )
    server = serve(b": ping\r\n\r\n" + events)
    ticks = iter([1, 1, 1.01, 1.02, 1.03, 1.04, 1.05, 1.05])
    monkeypatch.setattr(dynamo, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    row = Dynamo(URL).generate(MODEL, PROMPT, "private-scope", 2, worker=str(WORKER))
    head, body = server.recv(4096).split(b"\r\n\r\n", 1)
    assert head.startswith(b"POST /v1/completions HTTP/1.1")
    assert f"x-dynamo-worker-instance-id: {WORKER}".encode() in head
    assert f"x-request-id: {UUID(row['request_id'])}".encode() in head
    sent = json.loads(body)
    assert sent["prompt"] == PROMPT and sent["model"] == MODEL and sent["max_tokens"] == 2
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert sent["nvext"]["cache_salt"] == "private-scope"
    assert set(sent["nvext"]["extra_fields"]) == {
        "completion_token_ids",
        "prompt_token_ids",
        "worker_id",
    }
    assert row["ttft_ms"] == pytest.approx(20)
    assert row["ttft_source"] == "completion_token_ids"
    assert row["e2e_ms"] == pytest.approx(50)
    assert row["prompt_verified"] is True and row["worker"] == str(WORKER)
    assert row["cached_tokens"] == 2 and row["output_tokens"] == 2
    assert set(row) == {
        "request_id",
        "ttft_source",
        "ttft_ms",
        "e2e_ms",
        "worker",
        "prefill_worker",
        "decode_worker",
        "prompt_verified",
        "cached_tokens",
        "output_tokens",
    }
    assert capsys.readouterr() == ("", "")


def test_public_demand_is_unpinned_and_does_not_infer_reuse(serve):
    server = serve(stream({**TEXT, "overlap_blocks": 100}))
    row = Dynamo(URL).generate(MODEL, PROMPT, "", 3)
    head, body = server.recv(4096).split(b"\r\n\r\n", 1)
    assert b"x-dynamo-worker-instance-id" not in head
    assert "cache_salt" not in json.loads(body)["nvext"]
    assert row["cached_tokens"] is row["worker"] is row["output_tokens"] is None
    assert not row["prompt_verified"] and row["ttft_source"] == "text"


def test_explicit_cold_miss_and_completion_deltas(serve):
    serve(
        stream(
            {
                **TEXT,
                "usage": {"prompt_tokens_details": {"cached_tokens": 0}},
                "nvext": {"worker_id": {"decode_worker_id": WORKER}, "completion_token_ids": [10]},
            }
        )
    )
    row = Dynamo(URL).generate(MODEL, PROMPT, "", 1)
    assert row["cached_tokens"] == 0 and row["output_tokens"] == 1
    assert row["worker"] == str(WORKER)


@pytest.mark.parametrize("model", [MODEL, "unavailable"])
def test_discovery_only(serve, model):
    server = serve(json.dumps({"data": [{"id": MODEL}]}).encode(), "application/json")
    if model == MODEL:
        Dynamo(URL).check(model)
    else:
        with pytest.raises(DynamoError, match="unavailable"):
            Dynamo(URL).check(model)
    assert server.recv(4096).startswith(b"GET /v1/models HTTP/1.1")


@pytest.mark.parametrize(
    "reply",
    [
        stream({"error": {"message": "PRIVATE"}}),
        stream({"choices": [{"text": "PRIVATE", "finish_reason": "error: PRIVATE"}]}),
        stream({"choices": [{"text": "PRIVATE"}]}),
        stream({"choices": [{"text": "", "finish_reason": "stop"}]}),
        stream(TEXT)[: -len(DONE)],
        stream(TEXT, {"nvext": {"prompt_token_ids": [5, 6, 9]}}),
        stream(TEXT, {"usage": {"prompt_tokens": 4}}),
        stream(TEXT, {"usage": {"prompt_tokens_details": {"cached_tokens": 4}}}),
        stream(TEXT, {"usage": {"prompt_tokens_details": {"cached_tokens": True}}}),
        stream(TEXT, {"nvext": {"worker_id": {"prefill_worker_id": 41, "decode_worker_id": 9}}}),
        b"data: PRIVATE\r\n\r\n" + DONE,
        b"event: error\r\ndata: PRIVATE\r\n\r\n" + DONE,
    ],
)
def test_incomplete_or_inconsistent_stream_is_not_a_measurement(serve, reply):
    serve(reply)
    with pytest.raises(DynamoError) as error:
        Dynamo(URL).generate(MODEL, PROMPT, "", 1)
    assert "PRIVATE" not in str(error.value)


@pytest.mark.parametrize("ext", [{}, {"worker_id": {"decode_worker_id": WORKER + 1}}])
def test_pin_requires_matching_server_evidence(serve, ext):
    serve(stream({**TEXT, "nvext": ext}))
    with pytest.raises(DynamoError, match="requested worker"):
        Dynamo(URL).generate(MODEL, PROMPT, "", 1, worker=str(WORKER))


@pytest.mark.parametrize("status", [302, 401, 500])
def test_http_errors_do_not_include_body_or_retry(serve, status):
    serve(b"PRIVATE", "application/json", status)
    with pytest.raises(DynamoError, match=f"HTTP {status}$"):
        Dynamo(URL).generate(MODEL, PROMPT, "", 1)


def test_no_done_hits_wall_clock_timeout(serve):
    serve(b": ping\n\n", end=False)
    start = time.monotonic()
    with pytest.raises(DynamoError):
        Dynamo(URL, timeout=0.05).generate(MODEL, PROMPT, "", 2)
    assert time.monotonic() - start < 1


@pytest.mark.parametrize(
    "url",
    [
        "http://user:pass@localhost",
        "http://localhost?a=b",
        "http://localhost#debug",
        "http://example.org",
        "file:///tmp/",
    ],
)
def test_reject_unsafe_endpoint(url):
    with pytest.raises(DynamoError):
        Dynamo(url)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timeout(timeout):
    with pytest.raises(DynamoError):
        Dynamo(URL, timeout)


@pytest.mark.parametrize(
    "worker", ["1\r\nx-header: value", "-1", "18446744073709551616", "α", True]
)
def test_reject_invalid_worker(worker):
    with pytest.raises(DynamoError, match="numeric"):
        Dynamo(URL).generate(MODEL, PROMPT, "", 1, worker=worker)


@pytest.mark.parametrize("tokens", [[], "text", [True], [-1], [2**32]])
def test_reject_non_token_prompt(tokens):
    with pytest.raises(DynamoError, match="token IDs"):
        Dynamo(URL).generate(MODEL, tokens, "", 1)
