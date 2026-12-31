"""Offline two-worker FCFS simulation calibrated from the private-cache A100 pilot."""

import argparse
import json
from collections import Counter, defaultdict, deque
from heapq import heappop, heappush
from itertools import count
from pathlib import Path
from statistics import mean, median

from report_private import percentile
from study_private import GROUPS, PREFIX, schedule

from kvcue.serving.intent import IntentRouter

ARMS = ("locality-proxy", "reactive", "intent", "selective", "least-outstanding")
SCENARIOS = ("uneven", "both")
SEEDS = (67, 68, 69)


def calibrate(root):
    samples = defaultdict(list)
    for path in sorted(root.glob("*/run.json")):
        data = json.loads(path.read_text())
        rows = (
            data["demand"]
            + data["pressure"]
            + [h for h in data["hints"] if h["decision"] == "dispatch"]
        )
        for row in rows:
            pending = sum(
                j["worker"] == row["worker"]
                and j["submitted_ms"] < row["submitted_ms"] < j["finished_ms"]
                for j in rows
            )
            if pending < 8 and row["prompt_verified"]:
                role = {1: "warm", 4: "demand", 96: "pressure"}[row["output_tokens"]]
                key = (
                    role
                    if role == "pressure"
                    else role + ("-hit" if row["cached_tokens"] >= PREFIX else "-miss")
                )
                samples[key].append(row)
    if not samples:
        raise ValueError(f"No calibration records under {root}")
    return {
        key: dict(
            n=len(rows),
            first=median(r["ttft_ms"] for r in rows),
            duration=median(r["e2e_ms"] for r in rows),
        )
        for key, rows in samples.items()
    }


def simulate(arm, scenario, seed, costs, gap_ms=50):
    demand, pressure = schedule(seed, scenario, 96, gap_ms)
    router = IntentRouter(arm) if arm in ("reactive", "intent", "selective") else None
    cached = [set(range(GROUPS)), set()]
    queue = [deque(), deque()]
    load = [0, 0]
    events, rows = [], []
    decisions = Counter()

    serial = count()

    def push(at, priority, job):
        heappush(events, (at, priority, next(serial), job))

    for r in pressure:
        push(r["at"], 1, dict(r, role="pressure"))
    for r in demand:
        push(r["at"], 2, dict(r, role="demand"))
        if arm in ("intent", "selective") and r["index"] % 7 != 6:
            push(r["at"] - 100, 3, dict(r, role="warm", output=1, at=r["at"] - 100))

    def start(r, now):
        node = r["node"]
        hit = r.get("group") in cached[node]
        key = r["role"]
        if key != "pressure":
            key += "-hit" if hit else "-miss"
        cost = costs[key]
        r.update(
            hit=hit, start=now, ttft=now - r["at"] + cost["first"], finish=now + cost["duration"]
        )
        push(r["finish"], 0, r)

    while events:
        now, priority, _, r = heappop(events)
        i, group = r["index"], r.get("group")
        if priority == 0:
            node = r["node"]
            rows.append(r)
            load[node] -= 1
            if group is not None:
                cached[node].add(group)
                if router:
                    router.complete(group, node, now, warm=r["role"] == "warm")
            if queue[node]:
                start(queue[node].popleft(), now)
            continue
        if r["role"] == "pressure":
            node = r["target"]
        elif r["role"] == "warm":
            node, decision = router.hint(i, group, r["client"], now, tuple(load))
            decisions[decision] += 1
            if decision != "dispatch":
                continue
        elif router:
            node = router.route(i, group, now, tuple(load))
        elif arm == "least-outstanding":
            node = min(range(2), key=lambda n: load[n])
        else:
            node = min(range(2), key=lambda n: (group not in cached[n], load[n]))
        r["node"] = node
        load[node] += 1
        if load[node] <= 8:
            start(r, now)
        else:
            queue[node].append(r)

    fg = [r for r in rows if r["role"] == "demand"]
    if len(fg) != len(demand) or any(load):
        raise RuntimeError("incomplete replay")
    times = [r["ttft"] for r in fg]
    held = [r["ttft"] for r in fg if r["index"] % 7 == 6]
    metrics = dict(
        p50=percentile(times, 50),
        p95=percentile(times),
        p99=percentile(times, 99),
        held_p95=percentile(held),
        warm=decisions["dispatch"],
        on_B=sum(r["node"] for r in fg),
        hits=sum(r["hit"] for r in fg),
    )
    return dict(
        arm=arm, scenario=scenario, seed=seed, metrics=metrics, decisions=decisions, rows=rows
    )


def sensitivity(out, costs):
    lines = [
        "# CPU simulation of scheduling sensitivity",
        "",
        "Each cell averages five per-seed nearest-rank TTFT percentiles in ms. "
        "A win means a lower percentile than reactive scheduling for the same seed, "
        "gap and pressure. Counts show wins / ties / losses, rounded to microseconds.",
        "",
        "Each schedule uses 96 requests, 24 primed groups on A, two eight-slot FCFS "
        "workers and a 100 ms lead. Every seventh request is held out. The 13 held-out "
        "requests make their p95 the maximum. Slot and first-token times use fixed "
        "low-queue A100 pilot medians. These modeled outcomes exclude batching, "
        "eviction, host transfer and network variability.",
        "",
        "| Load | Gap ms | Policy | p95 | W/T/L | Held-out p95 | W/T/L | Warm-ups |",
        "|---|---:|---|---:|---|---:|---|---:|",
    ]
    seeds = list(range(70, 75))
    runs, summary = [], []
    for scenario in SCENARIOS:
        for gap in (30, 50, 75, 120):
            for arm in ARMS[1:]:
                values = [simulate(arm, scenario, seed, costs, gap)["metrics"] for seed in seeds]
                for seed, metrics in zip(seeds, values, strict=True):
                    runs.append(
                        dict(scenario=scenario, gap_ms=gap, arm=arm, seed=seed, metrics=metrics)
                    )
                if arm == "reactive":
                    baseline = values
                stats = dict(
                    scenario=scenario, gap_ms=gap, arm=arm, warm=mean(v["warm"] for v in values)
                )
                line = f"| {scenario} | {gap} | {arm} |"
                for key in ("p95", "held_p95"):
                    stats[key] = mean(v[key] for v in values)
                    line += f" {stats[key]:.2f} |"
                    if arm == "reactive":
                        line += " – |"
                        continue
                    deltas = [
                        round(v[key], 3) - round(b[key], 3)
                        for v, b in zip(values, baseline, strict=True)
                    ]
                    counts = [
                        sum(v < 0 for v in deltas),
                        deltas.count(0),
                        sum(v > 0 for v in deltas),
                    ]
                    stats[key + "_wtl"] = counts
                    line += " " + "/".join(map(str, counts)) + " |"
                lines.append(line + f" {stats['warm']:.1f} |")
                summary.append(stats)
    lines.extend(["", "## All 40 paired schedules per policy", ""])
    totals = {}
    for arm in ("intent", "selective", "least-outstanding"):
        totals[arm] = {}
        for key in ("p95_wtl", "held_p95_wtl"):
            cells = [r[key] for r in summary if r["arm"] == arm]
            counts = [sum(col) for col in zip(*cells, strict=True)]
            totals[arm][key] = counts
            lines.append(
                f"- {arm} {key[:-4]} had {counts[0]} wins, {counts[1]} ties and {counts[2]} losses."
            )
    out.mkdir(parents=True, exist_ok=False)
    data = dict(kind="cpu-simulation", costs=costs, totals=totals, summary=summary, runs=runs)
    (out / "summary.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="recalibrate from a private hardware run directory"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sweep", action="store_true", help="compare gaps using seeds 70–74")
    args = parser.parse_args()
    timings = Path("configs/serving/a100-timings.json")
    costs = calibrate(args.source) if args.source else json.loads(timings.read_text())
    if args.sweep:
        sensitivity(args.out or Path("runs/intent-sensitivity"), costs)
        return
    args.out = args.out or Path("runs/intent-sim")
    runs = [simulate(a, s, seed, costs) for s in SCENARIOS for a in ARMS for seed in SEEDS]
    lines = [
        "# CPU simulation of intent scheduling",
        "",
        "These are modeled outcomes. The locality proxy favors a completed prefix, then "
        "the shorter queue, then A. Least-outstanding uses the smaller live job count "
        "and chooses A on ties. Neither executes Dynamo. Each worker has eight "
        "independent FCFS slots. Only A initially holds all 24 groups. Completions publish "
        "prefixes immediately with no eviction, batching, host transfer or network model.",
        "",
        "Seeds 67–69 each replay 96 requests spaced 50 ms apart, 1,024 prefix tokens "
        "and 16 suffix tokens. Eligible hints arrive 100 ms early and can generate one token. "
        "Every seventh request has no hint. Load counts all unfinished jobs. Ties process "
        "completions, pressure, demand and hints in that order.",
        "",
        "Means of per-seed nearest-rank TTFT percentiles in ms and per-seed counts.",
        "",
        "| Load | Arm | p50 | p95 | p99 | Held-out p95 | Warm-ups | B demand | Hits |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    means = {}
    for s in SCENARIOS:
        means[s] = {}
        for a in ARMS:
            records = [r["metrics"] for r in runs if r["scenario"] == s and r["arm"] == a]
            stats = {k: mean(r[k] for r in records) for k in records[0]}
            means[s][a] = stats
            lines.append(f"| {s} | {a} | " + " | ".join(f"{v:.2f}" for v in stats.values()) + " |")
    lines += [
        "",
        "## Timing assumptions",
        "",
        f"Median client TTFT and end-to-end times from `{args.source or timings}` "
        "for verified prompts "
        "with fewer than eight earlier unfinished submissions to that worker approximate "
        "first-token and slot occupancy times. These include client overhead and can "
        "still include queueing. Constant service times limit tail accuracy.",
        "",
        "| Class | Samples | First token ms | Slot ms |",
        "|---|---:|---:|---:|",
    ]
    for k, c in sorted(costs.items()):
        lines.append(f"| {k} | {c['n']} | {c['first']:.2f} | {c['duration']:.2f} |")
    args.out.mkdir(parents=True, exist_ok=False)
    data = dict(kind="cpu-simulation", costs=costs, means=means, runs=runs)
    (args.out / "summary.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    report = "\n".join(lines) + "\n"
    (args.out / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
