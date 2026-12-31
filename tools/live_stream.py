"""Measure four paired streaming trials on one isolated, idle staging worker.

Run python tools/live_stream.py with KVCUE_APP_TOKEN and VLLM_API_KEY. Use
a smart service on 8787 with typing, KV events and worker default on 8000.
Override LIVE_SERVICE_PORT and LIVE_WORKER_PORT if needed. Enable prefix caching,
prompt token details, 16-token blocks and at least 8,194 context tokens.

Each arm fills the GPU cache with unrelated requests. A long follow-up and a
short, unrelated request then stream concurrently. TTFT starts at scheduled
Send, one second after typing, and ends at the first nonempty SSE text delta.
The paired arms alternate order. No throughput or general speedup claim.
"""

import asyncio
import json
import os
import secrets
from statistics import fmean
from time import monotonic

import httpx

from kvcue import VLLMBackend

MODEL = "Qwen/Qwen3-0.6B"
HISTORY = 7680
PAIRS = 4
ORIGIN = "http://127.0.0.1:" + str(int(os.getenv("LIVE_WORKER_PORT", "8000")))
SERVICE = "http://127.0.0.1:" + str(int(os.getenv("LIVE_SERVICE_PORT", "8787")))


class Failed(Exception):
    pass


def check(ok, label):
    if not ok:
        raise Failed(label)


def payload(tokens, salt, count):
    return dict(
        model=MODEL,
        prompt=tokens,
        cache_salt=salt,
        max_tokens=count,
        temperature=0,
        add_special_tokens=False,
        ignore_eos=True,
    )


def usage_hits(usage, prompt, count):
    check(usage["prompt_tokens"] == len(prompt), "prompt length")
    check(usage["completion_tokens"] == count, "completion length")
    hits = usage["prompt_tokens_details"]["cached_tokens"]
    check(type(hits) is int and 0 <= hits <= len(prompt), "cache accounting")
    return hits


async def stream(client, prompt, salt, deadline):
    body = payload(prompt, salt, 16)
    body.update(stream=True, stream_options={"include_usage": True})
    await asyncio.sleep(max(0, deadline - monotonic()))
    first = usage = None
    async with client.stream("POST", "/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if first is None and any(c.get("text") for c in chunk["choices"]):
                first = monotonic()
            if chunk.get("usage"):
                usage = chunk["usage"]
        else:
            raise Failed("incomplete SSE")
    check(first is not None and usage is not None, "missing text or final usage")
    return dict(
        ttft_ms=round(1000 * (first - deadline), 3), cached_tokens=usage_hits(usage, prompt, 16)
    )


async def exercise(cue, worker, report):
    backend = VLLMBackend(ORIGIN, MODEL, api_key=os.environ["VLLM_API_KEY"])
    try:
        check(not await backend.busy(), "worker busy")
        sample = backend.last_cache_sample
        check(sample and sample.block_size == 16, "worker cache metrics")
        capacity = sample.capacity
        check(2 * HISTORY <= capacity <= 262144, "use a bounded staging cache")
    finally:
        await backend.aclose()
    report.update(capacity=capacity, history_tokens=HISTORY, lead_ms=1000)

    async def prefill(tokens, salt):
        prompt = [*tokens, 1]
        r = await worker.post("/v1/completions", json=payload(prompt, salt, 1))
        usage = r.raise_for_status().json()["usage"]
        check(usage_hits(usage, prompt, 1) == 0, "unexpected seed or pressure hit")

    async def metrics():
        return (await cue.get("/v1/metrics")).raise_for_status().json()

    async def hint(handle):
        r = await cue.post("/v1/hints", json={**handle, "event": "typing"})
        check(r.raise_for_status().json()["decision"] == "queued", "hint admission")

    # Prime two HTTP connections and the streaming path outside the timed trials.
    await asyncio.gather(
        *(stream(worker, [31] * 512, secrets.token_urlsafe(), monotonic()) for _ in range(2))
    )
    # Rotate two sets of unrelated salts to bound the subscriber's event index.
    fills = [
        [
            (secrets.token_urlsafe(), min(8192, capacity + 1024 - i))
            for i in range(0, capacity + 1024, 8192)
        ]
        for _ in range(2)
    ]
    for pair in range(PAIRS):
        history = [1000 + secrets.randbelow(30000) for _ in range(HISTORY)]
        companion = secrets.token_urlsafe()
        r = await cue.post("/v1/prefixes", json={"token_ids": history, "worker": "default"})
        prefix = r.raise_for_status().json()
        handle = {"handle": prefix["handle"]}
        salt = prefix["cache_salt"]
        try:
            await prefill(history, salt)
            for arm in range(2):
                enabled = (pair + arm) % 2 == 1
                for other, length in fills[arm]:
                    await prefill([99] * length, other)
                # Let the worker publish removals. Never gate Send on KVCue.
                await asyncio.sleep(0.2)
                before = await metrics()
                deadline = monotonic() + 1
                streams = [
                    stream(worker, [*history, 2, 3], salt, deadline),
                    stream(worker, [77] * 512, companion, deadline),
                ]
                if pair % 2:
                    streams.reverse()
                result = await asyncio.gather(
                    *streams, hint(handle) if enabled else asyncio.sleep(0)
                )
                target, short = result[pair % 2], result[1 - pair % 2]
                row = dict(pair=pair + 1, hint=enabled, target=target, companion=short)
                report["trials"].append(row)
                after = await metrics()
                for key in ("hints", "residency_estimates", "completed"):
                    check(after.get(key, 0) - before.get(key, 0) == int(enabled), key)
                check(target["cached_tokens"] == (HISTORY if enabled else 0), "target reuse")
                check(short["cached_tokens"] == 0, "companion reuse")
        finally:
            (await cue.post("/v1/forget", json=handle)).raise_for_status()

    report["mean_ttft_ms"] = {
        label: {
            role: round(
                fmean(t[role]["ttft_ms"] for t in report["trials"] if t["hint"] == enabled), 3
            )
            for role in ("target", "companion")
        }
        for label, enabled in (("no_hint", False), ("typing", True))
    }


async def main():
    report = {"pass": False, "trials": []}
    try:
        async with (
            httpx.AsyncClient(
                base_url=SERVICE,
                trust_env=False,
                headers={"Authorization": "Bearer " + os.environ["KVCUE_APP_TOKEN"]},
            ) as cue,
            httpx.AsyncClient(
                base_url=ORIGIN,
                trust_env=False,
                timeout=60,
                headers={"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]},
            ) as worker,
        ):
            await exercise(cue, worker, report)
        report["pass"] = True
    except Exception as exc:
        report["error"] = str(exc) if type(exc) is Failed else type(exc).__name__
    print(json.dumps(report))
    return int(not report["pass"])


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
