"""Summarize private-cache A100 trials offline. Read each immediate child's run.json."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from kvcue.serving.metrics import changes

ARMS = ("off", "always", "adaptive")


def percentile(values, p=95):
    data = sorted(values)
    return data[(p * len(data) + 99) // 100 - 1] if data else None


def prefill(rows):
    if any(r["cached_tokens"] is None for r in rows):
        return None
    return sum(r["prompt_tokens"] - r["cached_tokens"] for r in rows)


def summarize(run):
    a, b = run["workers"]
    demand, pressure, hints = run["demand"], run["pressure"], run["hints"]
    warm = [h for h in hints if h["decision"] == "dispatch"]
    if not demand or a == b or run["arm"] not in ARMS or (run["arm"] == "off" and warm):
        raise ValueError("invalid arm, worker pair or demand")
    by_id = {r["index"]: r for r in demand}
    if len(by_id) != len(demand) or set(by_id) != set(range(len(demand))):
        raise ValueError("incomplete or duplicate demand")
    if len({h["index"] for h in hints}) != len(hints) or any(
        h["index"] not in by_id
        or h.get("group") != by_id[h["index"]].get("group")
        or (h["index"] % 7 == 6 and h["decision"] == "dispatch")
        for h in hints
    ):
        raise ValueError("invalid hint index or held-out dispatch")

    all_work = demand + pressure + warm
    for r in all_work:
        cached = r["cached_tokens"]
        if (
            r["worker"] not in (a, b)
            or r["prompt_verified"] is not True
            or not math.isfinite(r["ttft_ms"])
            or r["ttft_ms"] < 0
            or r["finished_ms"] < r["submitted_ms"]
            or r["output_tokens"] < 1
            or (cached is not None and not 0 <= cached <= r["prompt_tokens"])
        ):
            raise ValueError("unverified worker, prompt, completion or timing")
    prefix = run["prefix_tokens"]

    def hit(r):
        return r["cached_tokens"] is not None and r["cached_tokens"] >= prefix

    timely = [h for h in warm if h["finished_ms"] <= by_id[h["index"]]["submitted_ms"]]
    same = [h for h in timely if by_id[h["index"]]["worker"] == h["worker"]]
    held = [r for r in demand if r["index"] % 7 == 6]
    lag = [r["submitted_ms"] - r["scheduled_ms"] for r in demand]
    ttft = [r["ttft_ms"] for r in demand]
    samples = run["samples"]
    last = max(r["submitted_ms"] for r in demand)

    def worker_stats(worker):
        counters = run["metrics"].get(worker, {})

        def peak(name, end=math.inf):
            return max(
                (
                    s["workers"][worker][name]
                    for s in samples
                    if s["at_ms"] <= end and name in s["workers"][worker]
                ),
                default=None,
            )

        seconds = counters.get("vllm:request_queue_time_seconds_sum")
        completed = counters.get("vllm:request_success_total")
        return dict(
            demand=sum(r["worker"] == worker for r in demand),
            slowest_five=sum(
                r["worker"] == worker
                for r in sorted(demand, key=lambda r: r["ttft_ms"], reverse=True)[:5]
            ),
            pressure=sum(r["worker"] == worker for r in pressure),
            warmups=sum(h["worker"] == worker for h in warm),
            max_waiting=peak("vllm:num_requests_waiting"),
            max_waiting_before_last_submission=peak("vllm:num_requests_waiting", last),
            max_running=peak("vllm:num_requests_running", last),
            queue_ms_per_success=1000 * seconds / completed
            if completed and seconds is not None
            else None,
            queue_seconds=seconds,
            successes=completed,
            prefill_seconds=counters.get("vllm:request_prefill_time_seconds_sum"),
            prompt_tokens=counters.get("vllm:prompt_tokens_total"),
            local_hits=counters.get("vllm:prefix_cache_hits_total"),
            external_hits=counters.get("vllm:external_prefix_cache_hits_total"),
            l1_reads=counters.get("lmcache_mp_l1_read_chunks_total"),
            l1_writes=counters.get("lmcache_mp_l1_write_chunks_total"),
        )

    return dict(
        scenario=run["scenario"],
        seed=run["seed"],
        arm=run["arm"],
        demand=len(demand),
        pressure=len(pressure),
        held_out=len(held),
        within_150_ms=sum(t <= 150 for t in ttft),
        p50_ms=percentile(ttft, 50),
        p95_ms=percentile(ttft),
        p99_ms=percentile(ttft, 99),
        held_out_p95_ms=percentile(r["ttft_ms"] for r in held),
        lag_p95_ms=percentile(lag),
        scheduled_p95_ms=percentile(t + delay for t, delay in zip(ttft, lag, strict=True)),
        pressure_p95_ms=percentile(r["ttft_ms"] for r in pressure),
        warm_p95_ms=percentile(h["finished_ms"] - h["submitted_ms"] for h in warm),
        e2e_p95_ms=percentile(r["finished_ms"] - r["submitted_ms"] for r in demand),
        decisions=dict(Counter(h["decision"] for h in hints)),
        dispatched=len(warm),
        timely=len(timely),
        timely_same_worker=len(same),
        timely_same_worker_hit=sum(hit(by_id[h["index"]]) for h in same),
        full_hits=sum(hit(r) for r in demand),
        unknown_cache=sum(r["cached_tokens"] is None for r in all_work),
        verified_prompts=len(all_work),
        ttft_sources=dict(Counter(r["ttft_source"] for r in all_work)),
        demand_prefill=prefill(demand),
        pressure_prefill=prefill(pressure),
        warm_prefill=prefill(warm),
        total_prefill=prefill(all_work),
        sample_count=len(samples),
        workers={"A": worker_stats(a), "B": worker_stats(b)},
    )


def reduce_rows(rows):
    def total(key):
        return None if any(r[key] is None for r in rows) else sum(r[key] for r in rows)

    times = (
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "held_out_p95_ms",
        "lag_p95_ms",
        "scheduled_p95_ms",
        "warm_p95_ms",
        "pressure_p95_ms",
        "e2e_p95_ms",
    )
    counts = (
        "demand",
        "within_150_ms",
        "held_out",
        "pressure",
        "dispatched",
        "timely",
        "timely_same_worker",
        "timely_same_worker_hit",
        "full_hits",
        "unknown_cache",
        "verified_prompts",
        "demand_prefill",
        "pressure_prefill",
        "warm_prefill",
        "total_prefill",
    )
    return dict(
        scenario=rows[0]["scenario"],
        arm=rows[0]["arm"],
        seeds=sorted(r["seed"] for r in rows),
        targets={
            worker: {
                key: sum(r["workers"][worker][key] for r in rows)
                for key in ("demand", "slowest_five")
            }
            for worker in ("A", "B")
        },
        **{key: total(key) for key in counts},
        **{
            key: mean(r[key] for r in rows) if all(r[key] is not None for r in rows) else None
            for key in times
        },
    )


def fmt(value):
    return "–" if value is None else f"{value:.2f}"


def report(summary):
    verified = sum(r["verified_prompts"] for r in summary["runs"])
    missing = sum(r["unknown_cache"] for r in summary["runs"])
    lines = [
        "# Worker-local hint trial",
        "",
        "Nearest-rank TTFT in ms, averaged over per-seed percentiles. Every seventh demand "
        "is held out. Scheduled TTFT adds submission lag to each request before ranking.",
        f"All {verified:,} prompts were verified. Cache counts were unavailable on "
        f"{missing:,} requests.",
        "",
        "| Load | Arm | Seeds | Demand | p50 | p95 | p99 | Held-out p95 | Lag p95 |"
        " Scheduled p95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["groups"]:
        lines.append(
            f"| {r['scenario']} | {r['arm']} | {len(r['seeds'])} | {r['demand']} | "
            + " | ".join(
                fmt(r[k])
                for k in (
                    "p50_ms",
                    "p95_ms",
                    "p99_ms",
                    "held_out_p95_ms",
                    "lag_p95_ms",
                    "scheduled_p95_ms",
                )
            )
            + " |"
        )
    if summary["pairs"]:
        lines += [
            "",
            "## Paired latency changes",
            "",
            "Arm minus hints off in ms. Negative values favor preparation.",
            "",
            "| Load | Seed | Arm | p95 | Held-out p95 | p99 | Scheduled p95 |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for r in summary["pairs"]:
            lines.append(
                f"| {r['scenario']} | {r['seed']} | {r['arm']} | {fmt(r['p95_ms'])} | "
                f"{fmt(r['held_out_p95_ms'])} | {fmt(r['p99_ms'])} | {fmt(r['scheduled_p95_ms'])} |"
            )
    lines += [
        "",
        "## Preparation and reuse",
        "",
        "Counts are totals. A match requires a finished warm-up before submission, the same "
        "worker and full prefix reuse. Demand could have hit without preparation. Uncached "
        "prompt tokens estimate prefill. Total includes warm-ups and pressure. Dashes mean "
        "missing observations or an empty cohort.",
        "",
        "| Load | Arm | Full hits | Sent | Timely | Matches | Warm p95 ms | Demand tokens | "
        "Warm tokens | Pressure tokens | Total tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["groups"]:
        counts = " | ".join(
            "–" if r[k] is None else str(r[k])
            for k in ("demand_prefill", "warm_prefill", "pressure_prefill", "total_prefill")
        )
        lines.append(
            f"| {r['scenario']} | {r['arm']} | {r['full_hits']} | {r['dispatched']} | "
            f"{r['timely']} | {r['timely_same_worker_hit']} | {fmt(r['warm_p95_ms'])} | {counts} |"
        )
    lines += [
        "",
        "## Where the slowest requests ran",
        "",
        "A owned the initial prefixes. Only B received warm-ups. Dynamo chose the "
        "worker for each demand. Counts include the five slowest requests per seed.",
        "",
        "| Load | Arm | Demand A / B | Slowest five per seed A / B | TTFT ≤150 ms |",
        "|---|---|---:|---:|---:|",
    ]
    for r in summary["groups"]:
        a, b = r["targets"].values()
        lines.append(
            f"| {r['scenario']} | {r['arm']} | {a['demand']} / {b['demand']} | "
            f"{a['slowest_five']} / {b['slowest_five']} | {r['within_150_ms']} / {r['demand']} |"
        )
    lines += [
        "",
        "## Observed load by worker",
        "",
        "Pairs show A / B. Running and waiting peaks are sampled until the final demand "
        "submission. Queue time uses counter deltas for all successful requests including "
        "pressure and warm-ups through drain. These are scheduler observations. GPU activity "
        "requires separate hardware telemetry.",
        "",
        "| Load | Seed | Arm | Demand | Pressure | Warm-ups | Peak waiting | Peak running | "
        "Queue ms/request |",
        "|---|---:|---|---|---|---|---|---|---|",
    ]
    for r in summary["runs"]:
        lines.append(
            f"| {r['scenario']} | {r['seed']} | {r['arm']} | "
            + " | ".join(
                " / ".join(
                    fmt(v) if key == "queue_ms_per_success" else "–" if v is None else str(int(v))
                    for v in (r["workers"][w][key] for w in ("A", "B"))
                )
                for key in (
                    "demand",
                    "pressure",
                    "warmups",
                    "max_waiting_before_last_submission",
                    "max_running",
                    "queue_ms_per_success",
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def check_evidence(folder, data):
    """Reconcile the report input with the saved plan, raw replies and counters."""
    plan, primes, raw, snapshots = [
        json.loads((folder / f"{name}.json").read_text())
        for name in ("plan", "prime", "requests", "counters")
    ]
    for name in ("demand", "pressure"):
        expected = [(p["index"], p["at"], p.get("group")) for p in plan[name]]
        actual = [(r["index"], r["scheduled_ms"], r.get("group")) for r in data[name]]
        if expected != actual:
            raise ValueError(f"{folder} unmatched {name} schedule")
    a, b = data["workers"]
    if not primes or any(
        p["cached_tokens"] != 0 or not p["prompt_verified"] or p["worker"] != a for p in primes
    ):
        raise ValueError(f"{folder} dirty or unverified prime")
    delta = changes(snapshots["before"], snapshots["after"])
    if data != dict(plan, **raw, metrics=delta):
        raise ValueError(f"{folder} mismatched saved evidence")
    warm = [h for h in data["hints"] if h["decision"] == "dispatch"]
    if any(h["worker"] != b or h["output_tokens"] != 1 for h in warm) or any(
        r["worker"] != data["workers"][p["target"]]
        for p, r in zip(plan["pressure"], data["pressure"], strict=True)
    ):
        raise ValueError(f"{folder} invalid pinned request")
    for worker in (a, b):
        counters = delta[worker]
        rows = [r for r in data["demand"] + data["pressure"] + warm if r["worker"] == worker]
        if any(value for k, value in counters.items() if k.startswith("lmcache_mp_l2_")):
            raise ValueError(f"{folder} unexpected shared activity")
        if "vllm:request_success_total" in counters and (
            counters["vllm:request_success_total"] != len(rows)
            or counters.get("vllm:prompt_tokens_total") != sum(r["prompt_tokens"] for r in rows)
            or counters.get("vllm:prefix_cache_hits_total", 0)
            + counters.get("vllm:external_prefix_cache_hits_total", 0)
            != sum(r["cached_tokens"] for r in rows)
        ):
            raise ValueError(f"{folder} worker counters disagree with replies")


def main(root):
    grouped = defaultdict(list)
    inputs = {}
    seen = set()
    namespaces = set()
    for path in sorted(root.glob("*/run.json")):
        data = json.loads(path.read_text())
        r = summarize(data)
        check_evidence(path.parent, data)
        if data["namespace"] in namespaces:
            raise ValueError("duplicate cache namespace")
        namespaces.add(data["namespace"])
        key = (r["scenario"], r["seed"])
        if (*key, r["arm"]) in seen:
            raise ValueError("duplicate scenario, seed and arm")
        seen.add((*key, r["arm"]))
        shape = (
            data["prefix_tokens"],
            *(
                sorted(
                    (x["index"], x["scheduled_ms"], x["prompt_tokens"], x.get("group"))
                    for x in data[k]
                )
                for k in ("demand", "pressure")
            ),
        )
        if inputs.setdefault(key, shape) != shape:
            raise ValueError("unmatched demand or pressure schedules")
        grouped[r["scenario"], r["arm"]].append(r)
    if not grouped:
        raise ValueError("no run.json files one level below the study folder")
    order = sorted(grouped, key=lambda k: (k[0], ARMS.index(k[1])))
    summary = dict(
        groups=[reduce_rows(grouped[k]) for k in order],
        runs=[r for k in order for r in grouped[k]],
        pairs=[],
    )
    controls = {(r["scenario"], r["seed"]): r for r in summary["runs"] if r["arm"] == "off"}
    for r in summary["runs"]:
        off = controls.get((r["scenario"], r["seed"]))
        if off is not None and r["arm"] != "off":
            pair = {k: r[k] for k in ("scenario", "seed", "arm")}
            for key in ("p95_ms", "held_out_p95_ms", "p99_ms", "scheduled_p95_ms"):
                pair[key] = r[key] - off[key] if r[key] is not None else None
            summary["pairs"].append(pair)
    text = report(summary)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (root / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
