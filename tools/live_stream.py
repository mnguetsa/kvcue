"""Measure paired streaming trials on one isolated, idle staging worker.

Run python tools/live_stream.py with KVCUE_APP_TOKEN and VLLM_API_KEY. Use
a smart service on 8787 with typing, KV events and worker default on 8000.
Override LIVE_SERVICE_PORT and LIVE_WORKER_PORT if needed. Enable prefix caching,
prompt token details, 16-token blocks and at least 8,194 context tokens.

Each arm fills the GPU cache with unrelated requests. A long follow-up and a
short, unrelated request then stream concurrently. TTFT starts at scheduled
Send, one second after typing, and ends at the first nonempty SSE text delta.
Use --pairs 100 for a longer run. Each block of four pairs balances which
arm runs first and which stream is dispatched first. Progress goes to stderr.
"""

import argparse
import asyncio
import json
import os
import random
import secrets
import sys
from contextlib import aclosing
from statistics import fmean
from time import monotonic

import httpx

from kvcue import VLLMBackend

MODEL = "Qwen/Qwen3-0.6B"
HISTORY = 7680
SEED = 42
ORIGIN = "http://127.0.0.1:" + str(int(os.getenv("LIVE_WORKER_PORT", "8000")))
SERVICE = "http://127.0.0.1:" + str(int(os.getenv("LIVE_SERVICE_PORT", "8787")))


class Failed(Exception):
    pass


def check(ok, label):
    if not ok:
        raise Failed(label)


def schedule(pairs):
    """Reproduce the same synthetic inputs and balanced ordering on each worker."""
    rng = random.Random(SEED)
    for _ in range(pairs // 4):
        order = [(a, b) for a in (False, True) for b in (False, True)]
        rng.shuffle(order)
        for hint_first, short_first in order:
            yield hint_first, short_first, [rng.randrange(1000, 31000) for _ in range(HISTORY)]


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


def prepare_stream(prompt, salt):
    body = payload(prompt, salt, 16)
    body.update(stream=True, stream_options={"include_usage": True})
    return prompt, json.dumps(body, separators=(",", ":")).encode()


async def stream(client, prepared, deadline):
    prompt, content = prepared
    first = usage = None
    done = False
    dispatch = monotonic()
    async with client.stream(
        "POST", "/v1/completions", content=content, headers={"Content-Type": "application/json"}
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                continue
            check(not done, "data after SSE completion")
            chunk = json.loads(data)
            if first is None and any(c.get("text") for c in chunk["choices"]):
                first = monotonic()
            if chunk.get("usage"):
                usage = chunk["usage"]
    check(done, "incomplete SSE")
    check(first is not None and usage is not None, "missing text or final usage")
    return dict(
        ttft_ms=round(1000 * (first - deadline), 3),
        cached_tokens=usage_hits(usage, prompt, 16),
        dispatch_lag_ms=round(1000 * (dispatch - deadline), 3),
    )


async def exercise(cue, worker, backend, report, pairs):
    check(not await backend.busy(), "worker busy")
    sample = backend.last_cache_sample
    check(sample and sample.block_size == 16, "worker cache metrics")
    capacity = sample.capacity
    check(2 * HISTORY <= capacity <= 262144, "use a bounded staging cache")
    report.update(capacity=capacity, history_tokens=HISTORY, lead_ms=1000, pairs=pairs, seed=SEED)

    async def prefill(tokens, salt):
        prompt = [*tokens, 1]
        r = await worker.post("/v1/completions", json=payload(prompt, salt, 1))
        usage = r.raise_for_status().json()["usage"]
        check(usage_hits(usage, prompt, 1) == 0, "unexpected seed or pressure hit")

    async def metrics():
        return (await cue.get("/v1/metrics")).raise_for_status().json()

    async def hint(handle):
        r = await cue.post("/v1/hints", json={**handle, "event": "typing"})
        return r.raise_for_status().json()["decision"]

    async def send(streams, deadline):
        await asyncio.sleep(max(0, deadline - monotonic()))
        return await asyncio.gather(*(stream(worker, body, deadline) for body in streams))

    # Prime two HTTP connections and the streaming path outside the timed trials.
    await asyncio.gather(
        *(
            stream(worker, prepare_stream([31] * 512, secrets.token_urlsafe()), monotonic())
            for _ in range(2)
        )
    )
    # Rotate two sets of unrelated salts to bound the subscriber's event index.
    fills = [
        [
            (secrets.token_urlsafe(), min(8192, capacity + 1024 - i))
            for i in range(0, capacity + 1024, 8192)
        ]
        for _ in range(2)
    ]
    for pair, (hint_first, short_first, history) in enumerate(schedule(pairs), start=1):
        companion = secrets.token_urlsafe()
        r = await cue.post("/v1/prefixes", json={"token_ids": history, "worker": "default"})
        prefix = r.raise_for_status().json()
        handle = {"handle": prefix["handle"]}
        salt = prefix["cache_salt"]
        try:
            await prefill(history, salt)
            for arm in range(2):
                enabled = hint_first != bool(arm)
                for other, length in fills[arm]:
                    await prefill([99] * length, other)
                # Let the worker publish removals. Never gate Send on KVCue.
                await asyncio.sleep(0.2)
                before = await metrics()
                initial = await backend.cache_sample()
                check(initial, "missing prefill sample")
                streams = [
                    prepare_stream([*history, 2, 3], salt),
                    prepare_stream([77] * 512, companion),
                ]
                if short_first:
                    streams.reverse()
                result, decision = await asyncio.gather(
                    send(streams, monotonic() + 1), hint(handle) if enabled else asyncio.sleep(0)
                )
                if short_first:
                    result.reverse()
                target, short = result
                row = dict(
                    pair=pair,
                    hint=enabled,
                    target=target,
                    companion=short,
                    short_first=short_first,
                    admission=decision,
                )
                report["trials"].append(row)
                after = await metrics()
                row["counters"] = {
                    k: after.get(k, 0) - before.get(k, 0)
                    for k in ("hints", "residency_estimates", "completed")
                }
                # Count new prompt tokens across warm-up and both demand streams.
                # A warm-up adds a single suffix token when the prefix was fully cold.
                expected = HISTORY + 2 + 512 + int(enabled)
                for _ in range(10):
                    final = await backend.cache_sample()
                    check(final, "missing post-send sample")
                    row["computed"] = final.computed - initial.computed
                    if row["computed"] >= expected:
                        break
                    await asyncio.sleep(0.05)
                print(json.dumps(row), file=sys.stderr, flush=True)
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
    # Keep every measured arm, including slow or missed preparations.
    for row in report["trials"]:
        enabled = row["hint"]
        check(row["admission"] == ("queued" if enabled else None), "hint admission")
        check(all(n == int(enabled) for n in row["counters"].values()), "hint counters")
        check(row["target"]["cached_tokens"] == (HISTORY if enabled else 0), "target reuse")
        check(row["companion"]["cached_tokens"] == 0, "companion reuse")
        check(row["computed"] == HISTORY + 2 + 512 + int(enabled), "prefill accounting")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=4)
    pairs = parser.parse_args().pairs
    if not 4 <= pairs <= 100 or pairs % 4:
        parser.error("--pairs must be a multiple of four from 4 to 100")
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
            aclosing(VLLMBackend(ORIGIN, MODEL, api_key=os.environ["VLLM_API_KEY"])) as backend,
        ):
            await exercise(cue, worker, backend, report, pairs)
        report["pass"] = True
    except Exception as exc:
        report["error"] = str(exc) if type(exc) is Failed else type(exc).__name__
    print(json.dumps(report))
    return int(not report["pass"])


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
