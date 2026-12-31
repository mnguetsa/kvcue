"""Paired HTTP measurements through Dynamo with two local-only simulated workers."""

import asyncio
import time
from collections import Counter

from kvcue.serving.plan import CHUNK, MODEL, Plan, tokens
from kvcue.serving.report import fmt, percentile
from kvcue.serving.run import replay, write

MODES = ("round-robin", "kv")


def measure(folder, trace, frontend, metrics):
    plan = Plan(**trace["settings"])
    seed = trace["seed"]
    workers = tuple(metrics())
    source, target = workers

    def send(worker, prompt):
        row = frontend.generate(MODEL, prompt, "", 1, worker=worker)
        if row["worker"] != worker:
            raise RuntimeError("Dynamo did not confirm the requested worker")
        return row

    # Check that the selected workers are independent. Changing the suffix
    # excludes a hit beyond the prefix. This probe uses a disjoint token stream.
    common = tokens(seed, "probe", 1, CHUNK)
    probe = [
        send(worker, common + tokens(seed, "tail", i, 16))
        for i, worker in enumerate((source, source, target))
    ]
    write(folder / "probe.json", dict(workers=workers, requests=probe))
    if probe[0]["cached_tokens"] or probe[2]["cached_tokens"]:
        raise RuntimeError("Unexpected reuse in a cold worker")
    if probe[1]["cached_tokens"] is not None and probe[1]["cached_tokens"] < CHUNK:
        raise RuntimeError("Repeated prefix was not reused by the simulated source worker")

    prefixes = [
        tokens(seed, "prefix", i, plan.prefix_tokens) for i in range(len(trace["publishers"]))
    ]
    priming = [
        send(source, prefix + tokens(seed, "prime", i, 16)) for i, prefix in enumerate(prefixes)
    ]
    write(folder / "priming.json", priming)
    if any(row["cached_tokens"] for row in priming):
        raise RuntimeError("A fresh fixture prefix unexpectedly found local state")
    time.sleep(plan.publish_ms / 1000)
    # Use the same open-loop replay as the hardware control. Neither predictor
    # runs in this experiment and no external cache endpoint is configured.
    records = asyncio.run(replay(trace, "local", frontend, None, workers, prefixes, metrics))
    write(folder / "observations.json", records)
    return analyze(trace, records, workers, probe)


def analyze(trace, records, workers, probe):
    if len(workers) != 2 or len(set(workers)) != 2:
        raise ValueError("Expected two distinct worker IDs")
    source, target = workers
    if records["hints"] or not records["samples"]:
        raise ValueError("Invalid local-only replay")
    for group in ("pressure", "demand"):
        for i, (row, req) in enumerate(zip(records[group], trace[group], strict=True)):
            at = req["at_ms"] if group == "pressure" else req["arrival_us"] / 1000
            if row["index"] != i or row["scheduled_ms"] != at:
                raise ValueError("Unexpected request schedule")
            if row["status"] == "ok" and (
                row["worker"] not in workers or (group == "pressure" and row["worker"] != source)
            ):
                raise ValueError("Unexpected route")
    ok = [r for r in records["demand"] if r["status"] == "ok"]
    pressure = [r for r in records["pressure"] if r["status"] == "ok"]
    elapsed = [r["ttft_ms"] for r in ok]
    hits = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
    waiting = [s["workers"][source].get("vllm:num_requests_waiting") for s in records["samples"]]
    return dict(
        workers=list(workers),
        submitted=len(trace["demand"]),
        errors=len(trace["demand"]) - len(ok),
        pressure_submitted=len(trace["pressure"]),
        pressure_errors=len(trace["pressure"]) - len(pressure),
        owner_peak_waiting=max((n for n in waiting if n is not None), default=None),
        owner_routes=sum(r["worker"] == source for r in ok),
        alternate_routes=sum(r["worker"] == target for r in ok),
        probe_cached_tokens=[p["cached_tokens"] for p in probe],
        cache_observations=len(hits),
        full_prefix_hits=sum(n >= trace["settings"]["prefix_tokens"] for n in hits),
        ttft_sources=dict(Counter(r["ttft_source"] for r in ok)),
        lag_p95_ms=percentile([r["lag_ms"] for r in records["demand"]], 95),
        **{f"p{p}_ms": percentile(elapsed, p) for p in (50, 95, 99)},
    )


def report(rows):
    lines = [
        "# Live Dynamo routing with simulated Mocker workers",
        "",
        "Two independent local prefix caches. No GPU, tensor transfer, shared storage or hints.",
        "TTFT is observed over HTTP against simulated generation. Times are milliseconds.",
        "",
        "| Scenario | Seed | Router | Errors / requests | Pressure errors / sent | "
        "Owner | Alternate | Full hits / observed | Peak waiting on owner | "
        "TTFT p50 | p95 | p99 | Driver lag p95 |",
        "| --- | ---: | --- |" + " ---: |" * 10,
    ]
    for row in rows:
        lines.append(
            f"| {row['scenario']} | {row['seed']} | {row['mode']} | "
            f"{row['errors']} / {row['submitted']} | "
            f"{row['pressure_errors']} / {row['pressure_submitted']} | "
            f"{row['owner_routes']} | {row['alternate_routes']} | "
            f"{row['full_prefix_hits']} / {row['cache_observations']} | "
            f"{fmt(row['owner_peak_waiting'])} | {fmt(row['p50_ms'])} | "
            f"{fmt(row['p95_ms'])} | {fmt(row['p99_ms'])} | {fmt(row['lag_p95_ms'])} |"
        )
    lines += [
        "",
        "The owner was primed before the measurement window. Only background traffic was pinned",
        "during replay. Each router started fresh on the same scheduled inputs.",
        "Missing cache counters are excluded from the observed denominator. A dash means unknown.",
        "Small samples give descriptive percentiles only. Tail metrics exclude failed requests.",
        "",
    ]
    return "\n".join(lines)
