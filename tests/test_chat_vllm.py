"""Exercise the chat gateway against one in-memory vLLM worker."""

import asyncio
import json
import runpy
import time
from pathlib import Path

import httpx
import pytest

from kvcue import KVCue, VLLMEvents

main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/chat_vllm.py"))["main"]


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", "https://worker.test/v1/")
    monkeypatch.setenv("VLLM_MODEL", "chat-test")
    monkeypatch.setenv("VLLM_API_KEY", "example-secret")
    requests = []
    sleep = asyncio.sleep

    async def typing(seconds):
        assert seconds == 1
        await sleep(0)  # Run the scheduled hint without a real typing delay.
        await sleep(0)  # Deliver the decision callback.

    monkeypatch.setattr(asyncio, "sleep", typing)

    def transport(*, busy=0, cached=0):
        def respond(request):
            assert request.url.host == "worker.test"
            assert request.headers["authorization"] == "Bearer example-secret"
            if request.url.path == "/metrics":
                return httpx.Response(
                    200,
                    text=f"vllm:num_requests_running {busy}\nvllm:num_requests_waiting 0\n",
                )
            body = json.loads(request.content)
            assert body["model"] == "chat-test" and body["add_special_tokens"] is False
            requests.append(body)
            if request.url.path == "/tokenize":
                messages = body["messages"]
                assert all(message["role"] in ("user", "assistant") for message in messages)
                assert body["add_generation_prompt"] is (len(messages) > 1)
                # Template adds a partial block whose final tokens change on the next turn.
                tokens = [21] * (8192 + 16 * (len(messages) - 1)) + [23, 24]
                return httpx.Response(200, json={"tokens": tokens})
            assert request.url.path == "/v1/completions"
            size = len(body["prompt"])
            usage = {"prompt_tokens": size, "completion_tokens": 1}
            if cached is not None:
                usage["prompt_tokens_details"] = {"cached_tokens": 8224 if size > 8226 else cached}
            choice = {"text": "first-answer", "index": 0, "finish_reason": "stop"}
            return httpx.Response(200, json={"choices": [choice], "usage": usage})

        return httpx.MockTransport(respond)

    return requests, transport


@pytest.mark.parametrize(
    ("mode", "busy", "outcome", "hits"),
    [
        ("shadow", 0, "would_warm", 0),
        ("smart", 0, "completed", 8192),
        ("smart", 0, "completed", 0),  # A completed warm-up can still miss.
        ("smart", 1, "busy", 0),
        ("off", 0, "off", 0),
    ],
)
def test_chat(mode, busy, outcome, hits, worker, capsys):
    requests, transport = worker
    args = [] if mode == "shadow" else ["--mode", mode]
    assert main(args, transport=transport(busy=busy, cached=hits)) == 0
    output = capsys.readouterr().out
    resume, typing = map(json.loads, output.splitlines())
    assert resume["event"] == "resume" and resume["outcome"] == outcome
    assert resume["registered_tokens"] == resume["shared_tokens"] == 8192
    assert resume["warm_before_send"] is (outcome == "completed")
    assert resume["cached_tokens"] == hits
    assert typing["event"] == "typing" and not typing["warm_before_send"]
    assert typing["outcome"] == ("off" if mode == "off" else "unknown_residency")
    assert typing["registered_tokens"] == typing["shared_tokens"] == typing["cached_tokens"] == 8224

    turns = [r["messages"] for r in requests if "messages" in r]
    assert [len(turn) for turn in turns] == [1, 3, 5]
    assert turns[-1][-2] == {"role": "assistant", "content": "first-answer"}
    calls = [r for r in requests if "prompt" in r]
    assert len({call["cache_salt"] for call in calls}) == 1
    assert not any(term in output for term in (calls[0]["cache_salt"], "first-answer", "secret"))
    if outcome == "completed":
        assert calls.pop(0)["prompt"] == [21] * 8192 + [0]
    assert [call["prompt"] for call in calls] == [
        [21] * 8224 + [23, 24],
        [21] * 8256 + [23, 24],
    ]


def test_demand_does_not_wait_for_warmup(worker, capsys):
    _, transport = worker
    responder = transport()
    submitted = asyncio.Event()

    async def delayed(request):
        if request.url.path == "/v1/completions":
            if json.loads(request.content)["max_tokens"] == 1:
                await asyncio.wait_for(submitted.wait(), timeout=0.5)
            else:
                submitted.set()
        return await responder.handle_async_request(request)

    assert main(["--mode", "smart"], transport=httpx.MockTransport(delayed)) == 0
    resume = json.loads(capsys.readouterr().out.splitlines()[0])
    assert resume["outcome"] == "completed" and not resume["warm_before_send"]
    assert resume["cached_tokens"] == 0


def test_missing_usage_details_are_not_reported_as_misses(worker, capsys):
    _, transport = worker
    assert main([], transport=transport(cached=None)) == 1
    assert "--enable-prompt-tokens-details" in capsys.readouterr().out


def test_reject_remote_http_before_sending_tokens(worker, monkeypatch):
    requests, transport = worker
    monkeypatch.setenv("VLLM_BASE_URL", "http://worker.test")
    assert main([], transport=transport()) == 1
    assert not requests


@pytest.mark.parametrize("evicted", [False, True])
def test_automatic_chat_uses_events_from_the_previous_demand(worker, monkeypatch, capsys, evicted):
    requests, transport = worker
    responder = transport()
    endpoint = "ipc:///private/path/kv.sock"
    feed = None
    hint = KVCue.hint

    def handle_only(self, tenant, handle, *, event):
        return hint(self, tenant, handle, event=event)

    async def start(self):
        nonlocal feed
        assert self.endpoint == endpoint
        feed = self

    async def respond(request):
        response = await responder.handle_async_request(request)
        if request.url.path == "/v1/completions":
            body = json.loads(request.content)
            if len(body["prompt"]) == 8226:
                # The worker caches full blocks of the first ordinary request.
                blocks = len(body["prompt"]) // 16
                store = {
                    "type": "BlockStored",
                    "medium": "GPU",
                    "block_size": 16,
                    "block_hashes": list(range(blocks)),
                    "parent_block_hash": None,
                    "token_ids": body["prompt"][: blocks * 16],
                    "extra_keys": [[body["cache_salt"]]] + [None] * (blocks - 1),
                }
                events = [store]
                if evicted:
                    events.append(
                        {
                            "type": "BlockRemoved",
                            "medium": "GPU",
                            "block_hashes": list(range(blocks)),
                        }
                    )
                feed.index.ingest(1, [time.time(), events, 0])
        return response

    monkeypatch.setattr(KVCue, "hint", handle_only)
    monkeypatch.setattr(VLLMEvents, "start", start)
    args = ["--mode", "smart", "--kv-events-endpoint", endpoint]
    assert main(args, transport=httpx.MockTransport(respond)) == 0
    output = capsys.readouterr().out
    resume, typing = map(json.loads, output.splitlines())
    assert resume["outcome"] == "unknown_residency" and resume["placement_at_send"] is None
    assert typing["outcome"] == ("completed" if evicted else "resident_or_short")
    assert typing["placement_at_send"] == {
        "worker": "default",
        "cached_tokens": 0 if evicted else 8224,
    }
    calls = [r for r in requests if "prompt" in r]
    assert [r["max_tokens"] for r in calls] == ([32, 1, 32] if evicted else [32, 32])
    assert len({r["cache_salt"] for r in calls}) == 1
    assert not any(term in output for term in (endpoint, calls[0]["cache_salt"], "secret"))


def test_reject_invalid_event_endpoint_before_sending_tokens(worker, capsys):
    requests, transport = worker
    assert main(["--kv-events-endpoint", "tcp://secret"], transport=transport()) == 1
    output = capsys.readouterr().out
    assert "private IPC" in output and "secret" not in output
    assert not requests
