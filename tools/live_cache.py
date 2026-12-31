"""Exercise two live KV event streams, natural eviction and routing under load.

Use only on an isolated staging host. This deliberately fills both GPU caches.
Requires a fresh smart service on 8788, workers a and b on 8000/8001, and
KVCUE_APP_TOKEN, KVCUE_OTHER_TOKEN and VLLM_API_KEY. See docs/verification.md.
"""

import asyncio
import json
import os
import secrets
from contextlib import AsyncExitStack
from time import monotonic

import httpx

from kvcue import VLLMBackend, VLLMEvents

MODEL = "Qwen/Qwen3-0.6B"
HISTORY = 7680
PORT = int(os.getenv("LIVE_WORKER_PORT", "8000"))
SERVICE = int(os.getenv("LIVE_SERVICE_PORT", "8788"))


def headers(key):
    return {"Authorization": "Bearer " + os.environ[key]}


def check(condition, name):
    if not condition:
        raise RuntimeError(name)


async def until(function, timeout=4):
    async with asyncio.timeout(timeout):
        while not (value := await function()):
            await asyncio.sleep(0.02)
        return value


async def exercise(stack, results):
    origins = {w: f"http://127.0.0.1:{PORT + i}" for i, w in enumerate("ab")}
    api = await stack.enter_async_context(
        httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{SERVICE}",
            headers=headers("KVCUE_APP_TOKEN"),
            trust_env=False,
        )
    )
    client = await stack.enter_async_context(
        httpx.AsyncClient(headers=headers("VLLM_API_KEY"), timeout=30, trust_env=False)
    )
    backends, feeds = {}, {}
    for i, (name, url) in enumerate(origins.items()):
        backend = VLLMBackend(url, MODEL, api_key=os.environ["VLLM_API_KEY"])
        stack.push_async_callback(backend.aclose)
        check(not await backend.busy(), f"worker {name} occupied or unreadable")
        check(backend.last_cache_sample is not None, "missing worker metrics")
        capacity = backend.last_cache_sample.capacity
        check(2 * HISTORY <= capacity <= 262144, "use a bounded staging cache")
        results[name + "_capacity"] = capacity
        backends[name] = backend
        feed = VLLMEvents(f"ipc://{os.environ['LIVE_IPC_DIR']}/w{i}.sock")
        stack.push_async_callback(feed.aclose)
        await feed.start()
        feeds[name] = feed
    await asyncio.sleep(0.35)

    async def demand(name, salt, tokens, count=1):
        res = await client.post(
            origins[name] + "/v1/completions",
            json={
                "model": MODEL,
                "cache_salt": salt,
                "prompt": [*tokens, 1],
                "temperature": 0,
                "max_tokens": count,
                "ignore_eos": True,
                "add_special_tokens": False,
            },
        )
        usage = res.raise_for_status().json()["usage"]
        check(usage["prompt_tokens"] == len(tokens) + 1, "changed prompt length")
        check(usage["completion_tokens"] == count, "generation length")
        return usage["prompt_tokens_details"]["cached_tokens"]

    async def fill(name, volume):
        while volume:
            length = min(volume, 8192)
            hits = await demand(name, secrets.token_urlsafe(32), [99] * length)
            check(hits == 0, "foreign-salt hit")
            volume -= length

    tokens = tuple([1000 + secrets.randbelow(30000)] * HISTORY)
    keys = []

    async def register(**options):
        body = {"token_ids": list(tokens), **options}
        p = (await api.post("/v1/prefixes", json=body)).raise_for_status().json()
        keys.append({"handle": p["handle"]})
        return p["cache_salt"]

    async def hint(index, expected, **options):
        async def stats():
            return (await api.get("/v1/metrics")).raise_for_status().json()

        async def idle():
            m = await stats()
            return m if not m["inflight"] else None

        before = await stats()
        data = {**keys[index], "event": "typing", **options}
        submitted = (await api.post("/v1/hints", json=data)).raise_for_status().json()
        check(submitted["decision"] == "queued", "admission")
        after = await until(idle)
        check(after.get(expected, 0) == before.get(expected, 0) + 1, "expected " + expected)
        result = await api.post("/v1/placement", json=keys[index])
        result.raise_for_status()
        return result.json() if result.status_code == 200 else None

    async def wait_count(w, expected):
        async def probe():
            return feeds[w].estimate(tokens, cache_salt=salt) == expected

        await until(probe)

    salt = await register()
    for options in ({}, {"worker": "a"}, {}, {"worker": "b"}):
        check(await register(**options) == salt, "salt drift")
    try:
        # Seed the same history on two real workers, then evict it on B only.
        for w in "ab":
            check(await demand(w, salt, tokens) == 0, "cold prefix hit")
            await wait_count(w, HISTORY)
        await fill("b", results["b_capacity"] + 1024)
        await wait_count("b", 0)
        await asyncio.sleep(0.1)
        results["preferred"] = await hint(0, "resident_or_short")
        check(results["preferred"] == dict(worker="a", cached_tokens=HISTORY), "placement A")
        other = await api.post("/v1/placement", json=keys[0], headers=headers("KVCUE_OTHER_TOKEN"))
        check(other.status_code == 204, "placement crossed tenants")
        results["a_hit"] = await demand("a", salt, tokens)
        check(results["a_hit"] == HISTORY, "worker A lost prefix")

        # Hold A with real decode work. The pinned hint must skip, the unpinned one can use B.
        load = asyncio.create_task(demand("a", secrets.token_urlsafe(32), [33] * 256, 512))
        try:
            await until(backends["a"].busy)
            check(not load.done(), "background demand ended early")
            check(await hint(2, "busy") is None, "busy pin")
            results["busy_pin"] = "busy"
            place = await hint(1, "completed")
            check(place and place["worker"] == "b" and not load.done(), "fallback while busy")
            await wait_count("b", HISTORY)
            results["b_hit"] = await demand("b", salt, tokens)
            check(results["b_hit"] == HISTORY, "B missed prepared prefix")
        finally:
            await load
        results["reroute"] = "b"

        # Both busy should never trigger a speculative request.
        loads = [
            asyncio.create_task(demand(w, secrets.token_urlsafe(32), [77] * 256, 256)) for w in "ab"
        ]
        try:
            for w in "ab":
                await until(backends[w].busy)
            check(await hint(3, "busy") is None and not any(t.done() for t in loads), "pool busy")
            results["busy_pool"] = "busy"
        finally:
            await asyncio.gather(*loads)

        # A long prefix remains reusable after pressure removes tail blocks.
        await demand("b", salt, tokens)
        await fill("b", results["b_capacity"] - 2048)
        await asyncio.sleep(0.25)
        remaining = feeds["b"].estimate(tokens, cache_salt=salt)
        results["partial_estimate"] = remaining
        check(remaining is not None and 0 < remaining < HISTORY, "expected partial eviction")
        hits = await demand("b", salt, tokens)
        results["partial_measured"] = hits
        check(hits == remaining, "partial hit mismatch")
        await wait_count("b", HISTORY)
        check(
            await hint(4, "resident_or_short") == dict(worker="b", cached_tokens=HISTORY), "refill"
        )
    finally:
        for key in keys:
            (await api.post("/v1/forget", json=key)).raise_for_status()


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
