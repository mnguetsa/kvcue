"""Send a handle-only hint through the HTTP service with two synthetic vLLM event feeds."""

import asyncio
import json
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import msgspec
import zmq.asyncio

from kvcue import cli


def test_hint_selects_worker_with_longest_cached_prefix(monkeypatch):
    tokens = [42] * 7680
    calls = []

    def respond(request):
        calls.append(request)
        if request.url.path == "/metrics":
            return httpx.Response(
                200, text="vllm:num_requests_running 0\nvllm:num_requests_waiting 0"
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"index": 0, "finish_reason": "length"}],
                "usage": {"prompt_tokens": len(tokens) + 1, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(
        cli, "VLLMBackend", partial(cli.VLLMBackend, transport=httpx.MockTransport(respond))
    )
    monkeypatch.setenv("ALPHA", "a" * 32)
    monkeypatch.setenv("BETA", "b" * 32)

    async def run(directory, stack):
        config = Path(directory) / "kvcue.toml"
        settings = '[settings]\nmode="smart"\n[tenants]\nalpha="ALPHA"\nbeta="BETA"\n'
        publishers = {}
        for name in ("a", "b"):
            endpoint = f"ipc://{directory}/{name}"
            pub = stack.enter_context(zmq.asyncio.Context.instance().socket(zmq.XPUB))
            pub.bind(endpoint)
            publishers[name] = pub
            settings += (
                f'[workers.{name}]\nbase_url="https://{name}.test"\nmodel="chat"\n'
                f'kv_events_endpoint="{endpoint}"\nkv_events_topic="kv"\n'
            )
        config.write_text(settings)
        cue, app = cli.load_service(config)
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer " + "a" * 32},
        )
        async with app.router.lifespan_context(app), client:
            response = await client.post("/v1/prefixes", json={"token_ids": tokens})
            prefix = response.raise_for_status().json()
            salt = prefix["cache_salt"]
            for blocks, (name, pub) in enumerate(publishers.items(), start=1):
                assert await asyncio.wait_for(pub.recv(), 3) == b"\x01kv"
                store = {
                    "type": "BlockStored",
                    "medium": "GPU",
                    "block_size": 16,
                    "block_hashes": list(range(blocks)),
                    "parent_block_hash": None,
                    "token_ids": tokens[: 16 * blocks],
                    "extra_keys": [[salt]] + [None] * (blocks - 1),
                }
                payload = msgspec.msgpack.encode([time.time(), [store], 0])
                await pub.send_multipart([b"kv", bytes(8), payload])
                source = cue._residency[name]
                async with asyncio.timeout(3):
                    while source.estimate(tuple(tokens), cache_salt=salt) != 16 * blocks:
                        await asyncio.sleep(0.005)

            handle = {"handle": prefix["handle"]}
            invalid = await client.post("/v1/hints", json={**handle, "cached_tokens": 0})
            assert invalid.status_code == 400
            result = await client.post("/v1/hints", json={**handle, "event": "typing"})
            assert result.json() == {"decision": "queued"}
            await cue.drain()
            assert [(r.method, str(r.url)) for r in calls] == [
                ("GET", "https://b.test/metrics"),
                ("POST", "https://b.test/v1/completions"),
            ]
            assert json.loads(calls[-1].content)["cache_salt"] == salt
            assert cue.metrics("alpha")["completed"] == 1
            placement = await client.post("/v1/placement", json=handle)
            assert placement.headers["cache-control"] == "no-store"
            assert placement.json() == {"worker": "b", "cached_tokens": 32}
            other = {"Authorization": "Bearer " + "b" * 32}
            denied = await client.post("/v1/placement", json=handle, headers=other)
            assert denied.status_code == 204 and not denied.content
            assert denied.headers["cache-control"] == "no-store"

    with TemporaryDirectory() as directory, ExitStack() as stack:
        asyncio.run(run(directory, stack))
