"""Check real KV event degradation, pressure thresholds and rolling admission limits.

Use two dedicated, idle vLLM workers as described in docs/verification.md.
This takes at least one minute and deliberately evicts cached data on worker A.
"""

import asyncio
import json
import os
import secrets
from contextlib import AsyncExitStack
from time import monotonic

import httpx

from kvcue import KVCue, Settings, VLLMBackend, VLLMEvents

MODEL = "Qwen/Qwen3-0.6B"
HISTORY = (5432,) * 7680
PORT = int(os.getenv("LIVE_WORKER_PORT", "8000"))


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


async def exercise(stack, report):
    key = os.environ["VLLM_API_KEY"]
    origin = [f"http://127.0.0.1:{PORT + i}" for i in range(2)]
    api = await stack.enter_async_context(
        httpx.AsyncClient(headers={"Authorization": "Bearer " + key}, timeout=30, trust_env=False)
    )
    endpoint = "ipc://" + os.environ["LIVE_IPC_DIR"] + "/w0.sock"

    async def demand(salt, ids=HISTORY, worker=0):
        response = await api.post(
            origin[worker] + "/v1/completions",
            json=dict(
                model=MODEL,
                prompt=[*ids, 1],
                cache_salt=salt,
                temperature=0,
                max_tokens=1,
                add_special_tokens=False,
            ),
        )
        usage = response.raise_for_status().json()["usage"]
        check(usage["prompt_tokens"] == len(ids) + 1, "tokenization")
        return usage["prompt_tokens_details"]["cached_tokens"]

    async def controller(worker=0, feed=None, **options):
        backend = VLLMBackend(origin[worker], MODEL, api_key=key)
        cue = KVCue(
            {"w": backend},
            settings=Settings(mode="smart", **options),
            residency=None if feed is None else {"w": feed},
        )
        await stack.enter_async_context(cue)
        return cue, cue.register("demo", HISTORY, worker="w")

    async def expect(pair, result, **opts):
        cue, handle = pair
        initial = cue.metrics("demo").get(result, 0)
        submitted = cue.hint("demo", handle, **opts)
        check(submitted in ("queued", result), "unexpected admission for " + result)
        await cue.drain()
        check(cue.metrics("demo").get(result, 0) == initial + 1, "expected " + result)

    async def listen(**options):
        source = VLLMEvents(endpoint, **options)
        stack.push_async_callback(source.aclose)
        await source.start()
        return source

    async def observed(feed, ids, salt, wanted):
        async with asyncio.timeout(3):
            while feed.estimate(ids, cache_salt=salt) != wanted:
                await asyncio.sleep(0.01)

    sample_backend = VLLMBackend(origin[0], MODEL, api_key=key)
    stack.push_async_callback(sample_backend.aclose)
    check(not await sample_backend.busy(), "worker A already busy")
    sample = sample_backend.last_cache_sample
    check(sample and 16384 <= sample.capacity <= 262144, "require bounded cache metrics")
    report["capacity"] = sample.capacity
    bad_key = secrets.token_urlsafe(32)
    denied = await api.get(origin[0] + "/v1/models", headers={"Authorization": "Bearer " + bad_key})
    check(denied.status_code == 401, "bad key status")
    invalid = VLLMBackend(origin[0], MODEL, api_key=bad_key)
    stack.push_async_callback(invalid.aclose)
    try:
        await invalid.warm(HISTORY, cache_salt=secrets.token_urlsafe(32))
    except RuntimeError as err:
        check(str(err) == "vLLM request failed", "upstream error redaction")
    else:
        raise RuntimeError("invalid worker key accepted")
    report["worker_rejected_bad_key"] = True

    fast = await listen(stale_seconds=0.5)
    limited = await listen(max_blocks=2)
    normal = await listen()
    mismatch = VLLMEvents(endpoint, topic="other")
    silent = await controller(
        feed=mismatch, heuristic_min_age_seconds=2, heuristic_min_turnovers=0.5
    )
    lost = await controller(feed=VLLMEvents(endpoint + ".missing"), heuristic_min_age_seconds=2)
    strict = await controller(heuristic_min_age_seconds=2, heuristic_min_turnovers=2.0)
    off = await controller(heuristic_enabled=False)
    empty = await controller(allowed_hints=())
    quota = await controller(worker=1, per_tenant_per_minute=1, cooldown_seconds=1)
    await expect(quota, "completed", cached_tokens=0)
    next_quota = (quota[0], quota[0].register("demo", HISTORY))
    await expect(next_quota, "rate_limited", cached_tokens=0)
    default = await controller()
    quiet = await controller(worker=1)
    began = monotonic()
    for pair in (default, quiet):
        await expect(pair, "unknown_residency")
    for pair in (default, quiet, silent, lost, strict):
        check(
            await demand(pair[0].cache_salt("demo"), worker=int(pair is quiet)) == 0, "initial hit"
        )
    salt = silent[0].cache_salt("demo")
    await observed(fast, HISTORY, salt, len(HISTORY))
    await observed(normal, HISTORY, salt, len(HISTORY))
    check(mismatch.estimate(HISTORY, cache_salt=salt) is None, "wrong topic")
    probe = secrets.token_urlsafe(32)
    await demand(probe, HISTORY[:16])
    await observed(limited, HISTORY[:16], probe, 16)
    await demand(secrets.token_urlsafe(32), HISTORY[:64])
    await observed(limited, HISTORY[:16], probe, None)
    await observed(fast, HISTORY, salt, None)
    check(normal.estimate(HISTORY, cache_salt=salt) == len(HISTORY), "unexpected expiry")
    probe = secrets.token_urlsafe(32)
    await demand(probe, HISTORY[:48])
    await observed(fast, HISTORY[:48], probe, 48)
    report["event_checks"] = ["topic mismatch", "index overflow", "idle expiry", "fresh data"]
    await asyncio.sleep(max(0, 6 - (monotonic() - began)))
    first = await sample_backend.cache_sample()
    remaining = sample.capacity + 2048
    while remaining:
        count = min(8192, remaining)
        check(await demand(secrets.token_urlsafe(32), (10,) * count) == 0, "pressure hit")
        remaining -= count
    await observed(normal, HISTORY, salt, 0)
    last = await sample_backend.cache_sample()
    report["new_prefill_tokens"] = last.computed - first.computed
    check(sample.capacity <= report["new_prefill_tokens"] < 2 * sample.capacity, "pressure budget")
    await expect(empty, "ignored_event", cached_tokens=0)
    await expect(off, "unknown_residency")
    await expect(strict, "unknown_residency")
    check(strict[0].metrics("demo").get("heuristic_checks") == 1, "strict threshold")
    for pair in (silent, lost):
        await expect(pair, "completed")
        check(pair[0].metrics("demo").get("heuristic_evictions") == 1, "missing fallback")
        check(await demand(pair[0].cache_salt("demo")) == len(HISTORY), "fallback miss")
    report["fallback_checks"] = [
        "disabled",
        "empty hints",
        "high threshold",
        "wrong topic",
        "no socket",
    ]
    await asyncio.sleep(max(0, 60.2 - (monotonic() - began)))
    await expect(quiet, "unknown_residency")
    check(quiet[0].metrics("demo").get("heuristic_checks") == 1, "quiet check skipped")
    await expect(default, "completed")
    check(default[0].metrics("demo").get("heuristic_evictions") == 1, "default threshold")
    for i, pair in enumerate((default, quiet)):
        hits = await demand(pair[0].cache_salt("demo"), worker=i)
        check(hits == len(HISTORY), "reuse")
        report[("prepared_hits", "quiet_hits")[i]] = hits
    await expect(next_quota, "completed", cached_tokens=0)
    report["rate_limit_reset"] = True


async def main():
    report = {"pass": False}
    start = monotonic()
    try:
        async with AsyncExitStack() as stack:
            await exercise(stack, report)
        report["pass"] = True
    except Exception as exc:
        report["error"] = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        report["line"] = exc.__traceback__.tb_next.tb_lineno if exc.__traceback__.tb_next else 0
    report["seconds"] = round(monotonic() - start, 2)
    print(json.dumps(report))
    return int(not report["pass"])


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
