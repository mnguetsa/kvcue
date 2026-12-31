"""Short paired A100 test with a single persistent Dynamo deployment."""

import argparse
import asyncio
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from kvcue.serving.adaptive import LocalAdmission
from kvcue.serving.intent import ARMS as INTENT_ARMS
from kvcue.serving.intent import IntentRouter
from kvcue.serving.metrics import changes
from kvcue.serving.plan import MODEL, REVISION, tokens
from kvcue.serving.probes import Endpoints

ARMS = ("off", "always", "adaptive")
PREFIX = 1024
GROUPS = 24


def schedule(seed, scenario, count, gap):
    rng = Random(seed)
    groups = []
    for _ in range((count + GROUPS - 1) // GROUPS):
        batch = list(range(GROUPS))
        rng.shuffle(batch)
        groups.extend(batch)
    demand = [
        dict(index=i, client=i % 8, group=groups[i], at=300 + i * gap, output=4)
        for i in range(count)
    ]
    pressure = []
    for at in range(0, demand[-1]["at"], 1700):
        for target in range(1 if scenario == "uneven" else 2):
            for _ in range(8 if at == 0 else 6):
                pressure.append(dict(index=len(pressure), at=at, target=target, output=96))
    return demand, pressure


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(data, allow_nan=False), file=f)


def execute(out, scenario, seed, arm, namespace, count, gap):
    out.mkdir(parents=True, exist_ok=False)
    ep = Endpoints()
    api, _ = ep.clients(False)
    workers = tuple(ep.metrics(True))
    source, target = workers
    demand, pressure = schedule(seed, scenario, count, gap)

    # First token separates cache state while keeping all lengths, the rest
    # of each prompt and every arrival identical across arms.
    def prompt(role, i, n):
        return [namespace, *tokens(seed, role, i, n - 1)]

    prefixes = [prompt("owner", group, PREFIX) for group in range(GROUPS)]
    inputs = [prefixes[r["group"]] + tokens(seed, "suffix", r["index"], 16) for r in demand]
    jobs = [prompt("background", r["index"], 128) for r in pressure]
    plan = dict(
        scenario=scenario,
        seed=seed,
        arm=arm,
        namespace=namespace,
        workers=workers,
        prefix_tokens=PREFIX,
        model=MODEL,
        revision=REVISION,
        lead_ms=100,
        demand=demand,
        pressure=pressure,
        gap_ms=gap,
    )
    save(out / "plan.json", plan)

    def prime(i):
        return api.generate(MODEL, prefixes[i] + [30001], "", 1, worker=source)

    with ThreadPoolExecutor(5) as pool:
        primes = list(pool.map(prime, range(GROUPS)))
    save(out / "prime.json", primes)
    if any(p["cached_tokens"] != 0 or not p["prompt_verified"] for p in primes):
        raise RuntimeError("dirty or unverified prime")
    time.sleep(0.15)
    before = ep.metrics(True)
    result = asyncio.run(
        replay(api, ep, workers, before, demand, pressure, inputs, jobs, prefixes, arm)
    )
    save(out / "requests.json", result)
    after = ep.metrics(True)
    save(out / "counters.json", dict(before=before, after=after))
    record = dict(plan, **result, metrics=changes(before, after))
    for row in (
        result["demand"]
        + result["pressure"]
        + [r for r in result["hints"] if r["decision"] == "dispatch"]
    ):
        if (
            not row["prompt_verified"]
            or row["worker"] not in workers
            or row["cached_tokens"] is None
        ):
            raise RuntimeError("incomplete prompt, worker or cached token evidence")
    save(out / "run.json", record)
    latencies = sorted(r["ttft_ms"] for r in result["demand"])
    print(
        out.name,
        "p95",
        round(latencies[(95 * len(latencies) - 1) // 100], 2),
        "B demand",
        sum(r["worker"] == target for r in result["demand"]),
        "scheduled hints",
        sum(r["decision"] == "dispatch" for r in result["hints"]),
        flush=True,
    )


async def replay(api, ep, workers, before, demand, pressure, inputs, jobs, prefixes, arm):
    target = workers[1]
    loop = asyncio.get_running_loop()
    started = time.monotonic()
    stop = asyncio.Event()
    gate = LocalAdmission()
    router = IntentRouter(arm) if arm in INTENT_ARMS[1:] else None
    pending = [0, 0]
    active = 0
    samples = [dict(at_ms=0, workers=before)]

    def now():
        return (time.monotonic() - started) * 1000

    async def wait(at):
        await asyncio.sleep(max(0, at - now()) / 1000)

    async def sample():
        while not stop.is_set():
            at = now()
            snap = await asyncio.to_thread(ep.metrics, False)
            samples.append(dict(at_ms=at, received_ms=now(), workers=snap))
            try:
                await asyncio.wait_for(stop.wait(), 0.1)
            except TimeoutError:
                pass

    def send(row, ids, worker, output):
        row.update(submitted_ms=now(), prompt_tokens=len(ids))
        answer = api.generate(MODEL, ids, "", output, worker=worker)
        return dict(**row, **answer, finished_ms=now())

    async def request(r, load=False):
        nonlocal active
        await wait(r["at"])
        i = r["index"]
        row = dict(index=i, scheduled_ms=r["at"])
        active += 1
        if load:
            node = r["target"]
            pending[node] += 1
            reply = await loop.run_in_executor(bg, send, row, jobs[i], workers[node], r["output"])
            pending[node] -= 1
        else:
            row.update(group=r["group"], client=r["client"])
            chosen = None
            if router:
                node = router.route(i, r["group"], now(), tuple(pending))
                row.update(selected=node, load=list(pending))
                pending[node] += 1
                chosen = workers[node]
            reply = await loop.run_in_executor(fg, send, row, inputs[i], chosen, r["output"])
            if router:
                pending[node] -= 1
                router.complete(r["group"], node, now())
            if reply["worker"] == target:
                gate.observe(r["group"], now())
        active -= 1
        return reply

    async def hint(r):
        at = r["at"] - 100
        await wait(at)
        t = now()
        if router:
            i, group, client = r["index"], r["group"], r["client"]
            row = dict(
                index=i,
                group=group,
                client=client,
                scheduled_ms=at,
                decision_ms=t,
                load=list(pending),
            )
            if t >= at + 100:
                return dict(**row, decision="expired")
            node, decision = router.hint(i, group, client, t, tuple(pending))
            row.update(selected=node, decision=decision)
            if decision != "dispatch":
                return row
            pending[node] += 1
            reply = await loop.run_in_executor(
                warm, send, row, prefixes[group] + [30002], workers[node], 1
            )
            pending[node] -= 1
            router.complete(group, node, now(), warm=True)
            return reply
        sample = samples[-1]
        gauges = sample["workers"][target]
        state = dict(
            age_ms=t - sample["at_ms"],
            running=gauges["vllm:num_requests_running"],
            waiting=gauges["vllm:num_requests_waiting"],
            pinned=pending[1],
            outstanding=active,
        )
        group = r["group"]
        decision = "expired" if t >= at + 100 else "dispatch"
        if arm == "adaptive" and decision == "dispatch":
            decision = gate.decide(group, r["client"], t, **state)
        row = dict(
            index=r["index"],
            scheduled_ms=at,
            decision_ms=t,
            decision=decision,
            group=group,
            client=r["client"],
            **state,
        )
        if decision != "dispatch":
            return row
        reply = await loop.run_in_executor(warm, send, row, prefixes[group] + [30002], target, 1)
        if arm == "adaptive":
            gate.finish(group, now(), True)
        return reply

    with (
        ThreadPoolExecutor(len(demand)) as fg,
        ThreadPoolExecutor(64) as bg,
        ThreadPoolExecutor(len(demand)) as warm,
    ):
        monitor = asyncio.create_task(sample())
        try:
            rows, jobs_done, hints = await asyncio.gather(
                asyncio.gather(*(request(r) for r in demand)),
                asyncio.gather(*(request(r, True) for r in pressure)),
                asyncio.gather(
                    *(
                        hint(r)
                        for r in demand
                        if arm not in ("off", "dynamo", "reactive") and r["index"] % 7 != 6
                    )
                ),
            )
        finally:
            stop.set()
            await monitor
    return dict(demand=rows, pressure=jobs_done, hints=hints, samples=samples, elapsed_ms=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--intent", action="store_true", help="compare four scheduling policies")
    parser.add_argument(
        "--quick", action="store_true", help="run both-worker check on first seed only"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[67, 68, 69])
    parser.add_argument(
        "--scenarios", choices=["uneven", "both"], nargs="+", default=["uneven", "both"]
    )
    parser.add_argument("--requests", type=int, default=96)
    parser.add_argument("--gap-ms", type=int, default=50)
    parser.add_argument("--namespace", type=int, default=secrets.randbelow(26000) + 1000)
    args = parser.parse_args()
    if not 14 <= args.requests <= 160 or not 20 <= args.gap_ms <= 100:
        parser.error("Use 14–160 requests and a 20–100 ms gap")
    args.out.mkdir(exist_ok=False, parents=True)
    slot = args.namespace
    arms = INTENT_ARMS if args.intent else ARMS
    for seed in args.seeds:
        for j, scenario in enumerate(args.scenarios):
            if args.quick and scenario == "both" and seed != args.seeds[0]:
                continue
            shift = (seed - 67 + j) % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                execute(
                    args.out / f"{scenario}-{seed}-{arm}",
                    scenario,
                    seed,
                    arm,
                    slot,
                    args.requests,
                    args.gap_ms,
                )
                slot += 1


if __name__ == "__main__":
    main()
