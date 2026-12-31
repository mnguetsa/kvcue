"""Use the default vLLM heuristic over HTTP without configuring a KV event feed."""

import asyncio
import json
from functools import partial

import httpx
import pytest

from kvcue import cli


@pytest.mark.parametrize(
    ("mode", "computed_since_registration", "outcome"),
    [
        ("smart", 65536, "completed"),
        ("shadow", 65536, "would_warm"),
        ("smart", 65535, "unknown_residency"),
    ],
)
def test_handle_only_hint_without_events(
    mode, computed_since_registration, outcome, monkeypatch, tmp_path, capsys
):
    config = tmp_path / "kvcue.toml"
    config.write_text(
        f'[settings]\nmode = "{mode}"\n'
        '[tenants]\nalpha = "ALPHA"\nbeta = "BETA"\n'
        '[workers.default]\nbase_url = "https://worker.test"\nmodel = "chat"\n'
        '[observability]\ndecision_log = "json"\n'
    )
    monkeypatch.setenv("ALPHA", "a" * 32)
    monkeypatch.setenv("BETA", "b" * 32)
    tokens = [42] * 7680
    calls = []
    warmups = []

    def respond(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/metrics":
            computed = 100000 if len(calls) == 1 else 100000 + computed_since_registration
            labels = '{engine="0",model_name="chat"}'
            return httpx.Response(
                200,
                text=(
                    'vllm:cache_config_info{engine="0",enable_prefix_caching="True",'
                    'block_size="16",num_gpu_blocks="4096"} 1.0\n'
                    f"vllm:request_prefill_kv_computed_tokens_sum{labels} {computed}.0\n"
                    f"vllm:num_requests_running{labels} 0\n"
                    f"vllm:num_requests_waiting{labels} 0\n"
                ),
            )
        warmups.append(json.loads(request.content))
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

    async def run():
        cue, app = cli.load_service(config)
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer " + "a" * 32},
        )
        now = 100.0
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: now)
        async with app.router.lifespan_context(app), client:
            response = await client.post("/v1/prefixes", json={"token_ids": tokens})
            prefix = response.raise_for_status().json()
            hint = {"handle": prefix["handle"], "event": "typing"}
            assert not calls
            now += 5
            # Run the scheduled callback, then its background baseline read.
            for _ in range(4):
                await asyncio.sleep(0)
            assert calls == [("GET", "/metrics")]

            now = 159.99
            early = await client.post("/v1/hints", json=hint)
            assert early.json() == {"decision": "unknown_residency"}
            assert len(calls) == 1

            now = 160.0
            other = {"Authorization": "Bearer " + "b" * 32}
            denied = await client.post("/v1/hints", headers=other, json=hint)
            assert denied.json() == {"decision": "unknown"}
            result = await client.post("/v1/hints", json=hint)
            assert result.json() == {"decision": "queued"}
            await cue.drain()
            metrics = (await client.get("/v1/metrics")).raise_for_status().json()
            assert metrics.get("heuristic_evictions", 0) == int(outcome != "unknown_residency")
            assert metrics.get("residency_estimates", 0) == 0
            assert metrics[outcome] == (2 if outcome == "unknown_residency" else 1)
            assert metrics["inflight"] == 0
            placement = await client.post("/v1/placement", json={"handle": prefix["handle"]})
            assert placement.status_code == 204 and not placement.content
            expected = [("GET", "/metrics")] * 2
            if outcome == "completed":
                expected.append(("POST", "/v1/completions"))
                assert warmups[0]["cache_salt"] == prefix["cache_salt"]
                assert warmups[0]["prompt"] == [*tokens, 0]
            assert calls == expected
            log = capsys.readouterr().out
            assert json.loads(log.splitlines()[-1])["decision"] == outcome
            assert prefix["handle"] not in log and prefix["cache_salt"] not in log

    asyncio.run(run())
