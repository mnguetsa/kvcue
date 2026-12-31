"""Exercise vLLM without a network connection or GPU."""

import asyncio
import json

import httpx
import pytest

from kvcue.vllm import VLLMBackend

IDLE = "vllm:num_requests_running 0\nvllm:num_requests_waiting 0.0\n"
CHOICE = {"index": 0, "text": "unused", "finish_reason": "length"}
USAGE = {"prompt_tokens": 4, "completion_tokens": 1}


def backend(handler, **kwargs):
    return VLLMBackend(
        "https://engine.test:443/v1/",
        "model",
        api_key="private-key",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_request_preserves_prompt_and_scope():
    requests = []

    def respond(request):
        requests.append(request)
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/metrics":
            return httpx.Response(200, text=IDLE)
        return httpx.Response(200, json={"choices": [CHOICE], "usage": USAGE})

    async def run():
        client = backend(respond)
        assert await client.healthy()
        assert not await client.busy()
        assert await client.warm((9, 15, 0), cache_salt="opaque-secret") is None
        await client.aclose()

    asyncio.run(run())
    assert [(r.method, r.url.path) for r in requests] == [
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("POST", "/v1/completions"),
    ]
    assert all(r.url.host == "engine.test" for r in requests)
    assert all(r.headers["authorization"] == "Bearer private-key" for r in requests)
    assert not requests[0].content and not requests[1].content
    assert json.loads(requests[2].content) == {
        "prompt": [9, 15, 0, 0],
        "model": "model",
        "cache_salt": "opaque-secret",
        "n": 1,
        "max_tokens": 1,
        "add_special_tokens": False,
        "temperature": 0,
        "stream": False,
    }


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_loopback_without_credentials(host):
    def respond(request):
        assert request.url == httpx.URL(f"http://{host}:8000/health")
        assert "authorization" not in request.headers
        return httpx.Response(200)

    async def run():
        client = VLLMBackend(f"http://{host}:8000", "model", transport=httpx.MockTransport(respond))
        assert await client.healthy()
        await client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "url",
    [
        "http://engine.test",
        "http://localhost.engine.test/v1",
        "https://key@engine.test",
        "http://localhost@engine.test",
        "http://localhost\\@engine.test",
        "https://engine.test?token=key",
        "https://engine.test#fragment",
        "https://engine.test/v1/completions",
        "https://engine.test:99999",
        "https://engine.test:",
        "ftp://localhost",
        "/v1",
    ],
)
def test_reject_unsafe_origin(url):
    with pytest.raises(ValueError, match="origin") as error:
        VLLMBackend(url, "model", api_key="private-key")
    assert url not in str(error.value)


@pytest.mark.parametrize(
    "args",
    [
        {"api_key": "test\nkey"},
        {"api_key": ""},
        {"timeout": float("inf")},
        {"timeout": float("nan")},
        {"timeout": 0},
        {"timeout": -1},
    ],
)
def test_invalid_config(args):
    with pytest.raises(ValueError):
        VLLMBackend("https://engine.test", "model", **args)


def test_invalid_scope_and_tokens_never_sent():
    async def run():
        client = backend(lambda request: pytest.fail("unexpected request"))
        for salt in (None, "", "   "):
            with pytest.raises(ValueError, match="salt"):
                await client.warm((1,), cache_salt=salt)
        for tokens in ((), (-1,), (True,), (1.0,), ("token",)):
            with pytest.raises(ValueError, match="token"):
                await client.warm(tokens, cache_salt="scope")
        await client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("text", "busy"),
    [
        (IDLE, False),
        (IDLE + 'vllm:num_requests_waiting_by_reason{reason="x"} 0', False),
        ('vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_waiting{engine="0"} 0', False),
        ('vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_waiting{engine="1"} 0', True),
        (IDLE + 'vllm:num_requests_waiting{engine="1"} 1', True),
        ("vllm:num_requests_running 2\nvllm:num_requests_waiting 0", True),
        ("vllm:num_requests_running 0\nvllm:num_requests_waiting 1", True),
        ("vllm:num_requests_running 0", True),
        ("vllm:num_requests_running NaN\nvllm:num_requests_waiting 0", True),
        ("vllm:num_requests_running{bad} 0\nvllm:num_requests_waiting{bad} 0", True),
        (IDLE + 'vllm:num_requests_waiting_by_reason{reason="capacity"} 2', True),
        ("# unrelated\nfoo 0", True),
        ("", True),
    ],
)
def test_busy(text, busy):
    async def run():
        client = backend(lambda request: httpx.Response(200, text=text))
        assert await client.busy() is busy
        await client.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"error": "secret"},
        {"choices": [CHOICE, CHOICE], "usage": USAGE},
        {"choices": [dict(CHOICE, finish_reason="error")], "usage": USAGE},
        {"choices": [CHOICE], "usage": dict(USAGE, prompt_tokens=3)},
        {"choices": [CHOICE], "usage": dict(USAGE, completion_tokens=0)},
        {"choices": [CHOICE], "usage": dict(USAGE, completion_tokens=True)},
        {"choices": [CHOICE], "usage": dict(USAGE, total_tokens=11)},
        {"choices": [dict(CHOICE, prompt_token_ids=[8, 1, 2, 0])], "usage": USAGE},
        {"choices": [dict(CHOICE, index=False)], "usage": USAGE},
    ],
)
def test_unexpected_completions(body):
    async def run():
        client = backend(lambda request: httpx.Response(200, json=body))
        with pytest.raises(RuntimeError, match="^Invalid vLLM completion$"):
            await client.warm((1, 2, 3), cache_salt="private")
        await client.aclose()

    asyncio.run(run())


def test_no_redirects_or_sensitive_errors():
    calls = []

    def redirect(request):
        calls.append(request)
        return httpx.Response(307, headers={"Location": "https://elsewhere.test"}, text="secret")

    async def run():
        client = backend(redirect)
        assert not await client.healthy()
        assert await client.busy()
        with pytest.raises(RuntimeError, match="^vLLM request failed$"):
            await client.warm((123,), cache_salt="private")
        await client.aclose()

    asyncio.run(run())
    assert len(calls) == 3 and all(r.url.host == "engine.test" for r in calls)


def test_bounded_stream_and_deadline():
    class BigBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"x" * (64 * 1024)
            yield b"x"
            pytest.fail("read past response cap")

    async def respond(request):
        if request.url.path == "/health":
            raise httpx.ReadError("credentials from server")
        if request.url.path == "/metrics":
            await asyncio.sleep(10)
        return httpx.Response(200, stream=BigBody(), headers={"content-type": "application/json"})

    async def run():
        client = backend(respond, timeout=0.05)
        assert not await client.healthy()
        assert await asyncio.wait_for(client.busy(), timeout=1)
        with pytest.raises(RuntimeError, match="^vLLM request failed$"):
            await client.warm((123,), cache_salt="private")
        await client.aclose()

    asyncio.run(run())
