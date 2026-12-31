"""Measure paired streaming trials on one isolated, idle staging worker.

Run python tools/live_stream.py with KVCUE_APP_TOKEN and VLLM_API_KEY. Use
a smart service on 8787 with typing, KV events and worker default on 8000.
Override LIVE_SERVICE_PORT and LIVE_WORKER_PORT if needed. Enable prefix caching,
prompt token details, 16-token blocks and at least 8,194 context tokens.

Each arm fills the GPU cache with unrelated requests. A follow-up and a
short, unrelated request then stream concurrently. TTFT starts at scheduled
Send, one second after typing, and ends at the first nonempty SSE text delta.
Use --pairs 100 and --history-tokens to repeat a published measurement.
For short controls use --expect-skip, or add --tuned-port to compare both
policies with one baseline. Each block of four histories balances pairwise
order and which stream is dispatched first. Progress goes to stderr.
"""

import argparse
import asyncio
import json
import os
import random
import secrets
import sys
from contextlib import AsyncExitStack, aclosing
from statistics import fmean
from time import monotonic

import httpx

from kvcue import VLLMBackend

MODEL = "Qwen/Qwen3-0.6B"
HISTORIES = (2048, 4096, 7680)
HISTORY = HISTORIES[-1]
COMPANION = 512
SEED = 42


class Failed(Exception):
    pass


def check(ok, label):
    if not ok:
        raise Failed(label)


def schedule(pairs, history_tokens=HISTORY):
    """Reproduce the same synthetic inputs and balanced ordering on each worker."""
    rng = random.Random(SEED)
    for _ in range(pairs // 4):
        order = [(a, b) for a in (False, True) for b in (False, True)]
        rng.shuffle(order)
        for hint_first, short_first in order:
            # Always draw the full history to preserve pair IDs and order across lengths.
            tokens = [rng.randrange(1000, 31000) for _ in range(HISTORY)]
            yield hint_first, short_first, tokens[:history_tokens]


def conditions(pair, hint_first, short_first, compare):
    """Keep the original pair order, inserting the short-history control.

    For each dispatch order in a four-history block, one history receives
    the exact reverse of the other's condition order. Rotate the insertion
    position so the default policy is not always measured in the middle.
    """
    order = ["tuned" if compare else "typing", "no_hint"]
    if compare:
        order.insert(((pair - 1) // 4 + int(short_first)) % 3, "default")
    return order if hint_first else order[::-1]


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


def verify_arm(row, history_tokens, expect_skip):
    hinted = row["hint"]
    warm = hinted and not expect_skip
    expected = None
    if hinted:
        expected = "short_history" if expect_skip else "queued"
    check(row["admission"] == expected, "hint admission")
    check(
        row["counters"]
        == {
            "hints": int(hinted),
            "short_history": int(hinted and expect_skip),
            "queued": int(warm),
            "residency_estimates": int(warm),
            "heuristic_checks": 0,
            "dispatched": int(warm),
            "completed": int(warm),
        },
        "hint counters",
    )
    check(row["target"]["cached_tokens"] == (history_tokens if warm else 0), "target reuse")
    check(row["companion"]["cached_tokens"] == 0, "companion reuse")
    check(row["computed"] == history_tokens + 2 + COMPANION + int(warm), "prefill accounting")


async def exercise(cue, worker, backend, report, pairs, history_tokens, expect_skip, tuned=None):
    check(not await backend.busy(), "worker busy")
    sample = backend.last_cache_sample
    check(sample and sample.block_size == 16, "worker cache metrics")
    capacity = sample.capacity
    check(2 * history_tokens <= capacity <= 262144, "use a bounded staging cache")
    report.update(
        capacity=capacity,
        history_tokens=history_tokens,
        lead_ms=1000,
        pairs=pairs,
        seed=SEED,
        expect_skip=expect_skip,
    )

    async def prefill(tokens, salt):
        prompt = [*tokens, 1]
        r = await worker.post("/v1/completions", json=payload(prompt, salt, 1))
        usage = r.raise_for_status().json()["usage"]
        check(usage_hits(usage, prompt, 1) == 0, "unexpected seed or pressure hit")

    async def metrics(service):
        return (await service.get("/v1/metrics")).raise_for_status().json()

    async def hint(service, handle):
        r = await service.post("/v1/hints", json={**handle, "event": "typing"})
        return r.raise_for_status().json()["decision"]

    async def forget(service, handle):
        (await service.post("/v1/forget", json=handle)).raise_for_status()

    async def send(streams, deadline):
        await asyncio.sleep(max(0, deadline - monotonic()))
        return await asyncio.gather(*(stream(worker, body, deadline) for body in streams))

    # Prime two HTTP connections and the streaming path outside the timed trials.
    await asyncio.gather(
        *(
            stream(worker, prepare_stream([31] * COMPANION, secrets.token_urlsafe()), monotonic())
            for _ in range(2)
        )
    )
    # Keep the pressure salts distinct between adjacent arms, even across histories.
    compare = tuned is not None
    clients = [cue, tuned] if compare else [cue]
    labels = ("no_hint", "default", "tuned") if compare else ("no_hint", "typing")
    fills = [
        [
            (secrets.token_urlsafe(), min(8192, capacity + 1024 - i))
            for i in range(0, capacity + 1024, 8192)
        ]
        for _ in labels
    ]
    trials = schedule(pairs, history_tokens)
    for pair, (hint_first, short_first, history) in enumerate(trials, start=1):
        companion = secrets.token_urlsafe()
        async with AsyncExitStack() as stack:
            # Each controller owns its handle and salt. Seed both histories
            # before applying the same eviction pressure ahead of every arm.
            registrations = {}
            for service in clients:
                body = {"token_ids": history, "worker": "default"}
                r = await service.post("/v1/prefixes", json=body)
                prefix = r.raise_for_status().json()
                handle = {"handle": prefix["handle"]}
                stack.push_async_callback(forget, service, handle)
                registrations[service] = (handle, prefix["cache_salt"])
                await prefill(history, prefix["cache_salt"])
            order = conditions(pair, hint_first, short_first, compare)
            for arm, condition in enumerate(order):
                enabled = condition != "no_hint"
                service = tuned if condition == "tuned" else cue
                handle, salt = registrations[service]
                for other, length in fills[arm]:
                    await prefill([99] * length, other)
                # Let the worker publish removals. Never gate Send on KVCue.
                await asyncio.sleep(0.2)
                before = await metrics(service)
                initial = await backend.cache_sample()
                check(initial, "missing prefill sample")
                streams = [
                    prepare_stream([*history, 2, 3], salt),
                    prepare_stream([77] * COMPANION, companion),
                ]
                if short_first:
                    streams.reverse()
                result, decision = await asyncio.gather(
                    send(streams, monotonic() + 1),
                    hint(service, handle) if enabled else asyncio.sleep(0),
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
                if compare:
                    row["condition"] = condition
                report["trials"].append(row)
                after = await metrics(service)
                row["counters"] = {
                    k: after.get(k, 0) - before.get(k, 0)
                    for k in (
                        "hints",
                        "short_history",
                        "queued",
                        "residency_estimates",
                        "heuristic_checks",
                        "dispatched",
                        "completed",
                    )
                }
                # Count new prompt tokens across warm-up and both demand streams.
                # A warm-up adds a single suffix token when the prefix was fully cold.
                expected = history_tokens + 2 + COMPANION + int(decision == "queued")
                for _ in range(10):
                    final = await backend.cache_sample()
                    check(final, "missing post-send sample")
                    row["computed"] = final.computed - initial.computed
                    if row["computed"] >= expected:
                        break
                    await asyncio.sleep(0.05)
                print(json.dumps(row), file=sys.stderr, flush=True)

    report["mean_ttft_ms"] = {
        label: {
            role: round(
                fmean(
                    t[role]["ttft_ms"]
                    for t in report["trials"]
                    if t.get("condition", "typing" if t["hint"] else "no_hint") == label
                ),
                3,
            )
            for role in ("target", "companion")
        }
        for label in labels
    }
    # Keep every measured arm, including slow or missed preparations.
    for row in report["trials"]:
        verify_arm(row, history_tokens, expect_skip or row.get("condition") == "default")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--history-tokens", type=int, choices=HISTORIES, default=HISTORY)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--expect-skip", action="store_true", help="expect short_history")
    controls.add_argument(
        "--tuned-port", type=int, help="second loopback KVCue service for short histories"
    )
    args = parser.parse_args()
    origin = "http://127.0.0.1:" + str(int(os.getenv("LIVE_WORKER_PORT", "8000")))
    service = "http://127.0.0.1:" + str(int(os.getenv("LIVE_SERVICE_PORT", "8787")))
    pairs = args.pairs
    if not 4 <= pairs <= 100 or pairs % 4:
        parser.error("--pairs must be a multiple of four from 4 to 100")
    if args.tuned_port is not None and (
        not 1 <= args.tuned_port <= 65535
        or args.history_tokens >= 4096
        or f"http://127.0.0.1:{args.tuned_port}" == service
    ):
        parser.error("--tuned-port requires a distinct port and a history below 4096 tokens")
    report = {"pass": False, "trials": []}
    try:
        headers = {"Authorization": "Bearer " + os.environ["KVCUE_APP_TOKEN"]}
        async with (
            AsyncExitStack() as stack,
            httpx.AsyncClient(
                base_url=service,
                trust_env=False,
                headers=headers,
            ) as cue,
            httpx.AsyncClient(
                base_url=origin,
                trust_env=False,
                timeout=60,
                headers={"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]},
            ) as worker,
            aclosing(VLLMBackend(origin, MODEL, api_key=os.environ["VLLM_API_KEY"])) as backend,
        ):
            tuned = None
            if args.tuned_port is not None:
                tuned = await stack.enter_async_context(
                    httpx.AsyncClient(
                        base_url=f"http://127.0.0.1:{args.tuned_port}",
                        trust_env=False,
                        headers=headers,
                    )
                )
            await exercise(
                cue, worker, backend, report, pairs, args.history_tokens, args.expect_skip, tuned
            )
        report["pass"] = True
    except Exception as exc:
        report["error"] = str(exc) if type(exc) is Failed else type(exc).__name__
    print(json.dumps(report))
    return int(not report["pass"])


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
