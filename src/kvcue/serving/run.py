"""Open-loop client, background pressure and advance-read streams on separate pools."""

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

from kvcue.gateway.io_policy import IOPolicy, SpeculativeBudget
from kvcue.serving.metrics import changes
from kvcue.serving.plan import ARMS, CACHE_MODEL, KV_BYTES_PER_TOKEN, MODEL, Plan, tokens
from kvcue.serving.probes import Endpoints, probe


def write(path: Path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Admission:
    """Reserve bytes at dispatch. The caller serializes decisions on one event loop."""

    def __init__(self, plan):
        self.plan = plan
        self.budget = SpeculativeBudget(
            IOPolicy(False, "fetch", 0, plan.rate_mib_s, plan.burst_mib)
        )
        self.active = {}
        self.until = {}

    def admit(self, now, at, group, client):
        if now >= at + 500:
            return "expired"
        if group in self.active or now < self.until.get(group, 0):
            return "duplicate"
        if len(self.active) >= self.plan.slots or client in self.active.values():
            return "capacity"
        if not self.budget.reserve(int(now * 1000), self.plan.prefix_tokens * KV_BYTES_PER_TOKEN):
            return "bandwidth"
        self.active[group] = client
        return "dispatch"

    def finish(self, group, until, loaded):
        del self.active[group]
        if loaded:
            self.until[group] = until


async def replay(trace, arm, frontend, target_cache, workers, prefixes, read_metrics):
    plan = Plan(**trace["settings"])
    seed = trace["seed"]
    source, target = workers
    gate = Admission(plan)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    started = time.monotonic()

    def now():
        return (time.monotonic() - started) * 1000

    async def wait(until):
        await asyncio.sleep(max(0, until - now()) / 1000)

    async def sample():
        samples = []
        while not stop.is_set():
            reading = await asyncio.to_thread(read_metrics)
            if set(reading) != set(workers):
                raise RuntimeError("worker set changed during experiment")
            samples.append(dict(at_ms=now(), workers=reading))
            try:
                await asyncio.wait_for(stop.wait(), 0.2)
            except TimeoutError:
                pass
        return samples

    def request(i, row, pressure):
        if pressure:
            prompt = tokens(seed, "pressure", i, 128)
            at = row["at_ms"]
            length = 96
        else:
            prompt = prefixes[row["prefix_group"]] + tokens(seed, "suffix", i, row["suffix_tokens"])
            at = row["arrival_us"] / 1000
            length = row["output_tokens"]
        sent = now()
        record = dict(index=i, scheduled_ms=at, submitted_ms=sent, lag_ms=sent - at)
        try:
            result = frontend.generate(
                MODEL, prompt, "", length, worker=source if pressure else None
            )
            if result["worker"] not in workers:
                raise RuntimeError("unverified worker")
            return dict(**record, status="ok", **result, finished_ms=now())
        except RuntimeError as exc:
            return dict(**record, status="error", error=type(exc).__name__, finished_ms=now())

    async def demand(i, row, pressure=False):
        await wait(row["at_ms"] if pressure else row["arrival_us"] / 1000)
        return await loop.run_in_executor(
            background if pressure else foreground, request, i, row, pressure
        )

    async def warm(h):
        at, group = h["at_ms"], h["group"]
        await wait(at)
        start = now()
        row = dict(**h, target=target, dispatch_ms=start, charged_bytes=0)
        if start >= h.get("cancel_ms", float("inf")):
            return dict(**row, status="cancelled")
        decision = gate.admit(start, at, group, h["client"])
        if decision != "dispatch":
            return dict(**row, status=decision)
        row["charged_bytes"] = plan.prefix_tokens * KV_BYTES_PER_TOKEN
        # The target is the alternate node for both predictors. No final
        # worker assignment or future prompt enters the decision.
        try:
            reply = await loop.run_in_executor(
                speculative, target_cache.prefetch, CACHE_MODEL, prefixes[group], ""
            )
        except RuntimeError as exc:
            reply = dict(status="error", error=type(exc).__name__)
        done = now()
        gate.finish(group, at + 500, bool(reply.get("found_keys")))
        return dict(**row, **reply, finished_ms=done, duration_ms=done - start)

    hints = trace[arm] if arm in ("client", "server") else []
    # One connection per outstanding request. Slow completions must not
    # pace later arrivals in the default 160 + 132 request study. Threads
    # start on demand and remain bounded for larger custom traces.
    with (
        ThreadPoolExecutor(160) as foreground,
        ThreadPoolExecutor(160) as background,
        ThreadPoolExecutor(plan.slots) as speculative,
    ):
        timer = asyncio.create_task(sample())
        try:
            rows, load, signals = await asyncio.gather(
                asyncio.gather(*(demand(i, r) for i, r in enumerate(trace["demand"]))),
                asyncio.gather(*(demand(i, r, True) for i, r in enumerate(trace["pressure"]))),
                asyncio.gather(*(warm(h) for h in hints)),
            )
        finally:
            stop.set()
            samples = await timer
    return dict(demand=rows, pressure=load, hints=signals, samples=samples)


def execute(root: Path, trace: dict, arm: str, endpoints: Endpoints | None = None):
    endpoints = endpoints or Endpoints()
    if arm not in ARMS:
        raise ValueError("unknown serving arm")
    root.mkdir(exist_ok=False, parents=True)
    write(root / "trace.json", trace)
    plan = Plan(**trace["settings"])
    shared = arm != "local"
    frontend, caches = endpoints.clients(shared)
    check = probe(endpoints, frontend, caches, trace["seed"], plan.publish_ms)
    write(root / "probe.json", check)
    workers = check["workers"]
    prefixes = [
        tokens(trace["seed"], "prefix", i, plan.prefix_tokens)
        for i in range(len(trace["publishers"]))
    ]
    publications = []
    for i, prefix in enumerate(prefixes):
        result = frontend.generate(
            MODEL, prefix + tokens(trace["seed"], "prime", i, 16), "", 1, worker=workers[0]
        )
        if result["cached_tokens"]:
            raise RuntimeError("a priming request found pre-existing KV")
        publications.append(result)
    write(root / "publication.json", publications)
    time.sleep(plan.publish_ms / 1000)
    before = endpoints.metrics(shared)
    records = asyncio.run(
        replay(
            trace,
            arm,
            frontend,
            caches[1] if shared else None,
            workers,
            prefixes,
            lambda: endpoints.metrics(False),
        )
    )
    for name, rows in records.items():
        with (root / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
    after = endpoints.metrics(shared)
    write(root / "metrics.json", dict(before=before, after=after, delta=changes(before, after)))
    return sum(r["status"] == "error" for r in chain(records["demand"], records["pressure"]))
