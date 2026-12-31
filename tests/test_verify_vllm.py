"""Verify the staging probe against an in-memory vLLM transport only."""

import json
import runpy
from pathlib import Path

import httpx
import pytest

probe = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/verify_vllm.py"))
main = probe["main"]
prefix = list(probe["PREFIX"])


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", "https://engine.test/v1")
    monkeypatch.setenv("VLLM_MODEL", "test-model")
    monkeypatch.setenv("VLLM_API_KEY", "test-secret")
    requests = []

    def make_transport(cached=(0, 512, 0), busy=0):
        hits = iter(cached)

        def respond(request):
            requests.append(request)
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/metrics":
                return httpx.Response(
                    200,
                    text=f"vllm:num_requests_running {busy}\nvllm:num_requests_waiting 0\n",
                )
            usage = {"prompt_tokens": len(prefix) + 1, "completion_tokens": 1}
            if (count := next(hits)) is not None:
                usage["prompt_tokens_details"] = {"cached_tokens": count}
            choice = {"index": 0, "finish_reason": "length"}
            return httpx.Response(200, json={"choices": [choice], "usage": usage})

        return httpx.MockTransport(respond)

    return requests, make_transport


def test_same_worker_salt_and_distinct_control(engine, capsys):
    requests, transport = engine
    assert main(transport()) == 0
    output = capsys.readouterr().out
    assert "PASS" in output and "test-secret" not in output
    assert all(r.url.host == "engine.test" for r in requests)
    assert all(r.headers["authorization"] == "Bearer test-secret" for r in requests)
    completions = [r for r in requests if r.method == "POST"]
    assert all(r.url.path == "/v1/completions" for r in completions)
    warm, hit, miss = [json.loads(r.content) for r in completions]
    assert all(p["model"] == "test-model" for p in (warm, hit, miss))
    assert warm["prompt"] == prefix + [0]
    assert hit["prompt"] == miss["prompt"] == prefix + [1]
    assert warm["cache_salt"] == hit["cache_salt"] != miss["cache_salt"]
    assert all(p["cache_salt"] not in output for p in (warm, hit, miss))


@pytest.mark.parametrize(
    ("cached", "message"),
    [
        ((0, 0), "enable-prefix-caching"),
        ((0, 256), "enable-prefix-caching"),
        ((0, None), "enable-prompt-tokens-details"),
        ((0, 512, None), "enable-prompt-tokens-details"),
        ((0, 512, False), "enable-prompt-tokens-details"),
        ((0, 512, 16), "cross-tenant"),
    ],
)
def test_probe_fails_without_verified_reuse_and_isolation(engine, capsys, cached, message):
    _, transport = engine
    assert main(transport(cached)) == 1
    assert message in capsys.readouterr().out


def test_no_generation_on_busy_worker(engine, capsys):
    requests, transport = engine
    assert main(transport(busy=1)) == 1
    assert "idle capacity" in capsys.readouterr().out
    assert all(r.method != "POST" for r in requests)


def test_invalid_origin_fails_without_exposing_credentials(engine, monkeypatch, capsys):
    requests, transport = engine
    monkeypatch.setenv("VLLM_BASE_URL", "http://secret@engine.test:8000")
    assert main(transport()) == 1
    assert not requests
    assert "secret" not in capsys.readouterr().out
