"""Reconcile and compare four paired intent scheduling arms offline."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import mean

import report_private as base

from kvcue.serving.intent import ARMS
from kvcue.serving.metrics import changes

TIMES = ("p95_ms", "p99_ms", "held_out_p95_ms", "scheduled_p95_ms")
COUNTS = ("within_150_ms", "held_out_within_150_ms", "total_prefill", "warm_prefill")


def check_evidence(folder, run):
    plan, primes, raw, snapshots = [
        json.loads((folder / f"{name}.json").read_text())
        for name in ("plan", "prime", "requests", "counters")
    ]
    workers = plan["workers"]
    delta = changes(snapshots["before"], snapshots["after"])
    if run != dict(plan, **raw, metrics=delta) or set(delta) != set(workers):
        raise ValueError(f"{folder} mismatched saved evidence")
    if len(primes) != 24 or any(
        p["cached_tokens"] != 0 or not p["prompt_verified"] or p["worker"] != workers[0]
        for p in primes
    ):
        raise ValueError(f"{folder} missing, dirty or unverified prime")
    arm = run["arm"]
    prefix = run["prefix_tokens"]
    for name in ("demand", "pressure"):
        for p, r in zip(plan[name], run[name], strict=True):
            if (r["index"], r["scheduled_ms"], r.get("group"), r.get("client")) != (
                p["index"],
                p["at"],
                p.get("group"),
                p.get("client"),
            ):
                raise ValueError(f"{folder} unmatched {name} plan")
            if (
                r["prompt_tokens"] != (prefix + 16 if name == "demand" else 128)
                or r["output_tokens"] > p["output"]
            ):
                raise ValueError(f"{folder} invalid {name} token counts")
            if name == "pressure":
                selected = p["target"]
            elif arm != "dynamo":
                selected = r["selected"]
            else:
                continue
            if (
                type(selected) is not int
                or selected not in (0, 1)
                or workers[selected] != r["worker"]
            ):
                raise ValueError(f"{folder} mismatched selected worker")
    eligible = {p["index"]: p for p in plan["demand"] if p["index"] % 7 != 6 and arm in ARMS[2:]}
    if {r["index"] for r in run["hints"]} != eligible.keys():
        raise ValueError(f"{folder} unmatched hints")
    warm = []
    decisions = (
        {"reserve", "expired"}
        if arm == "intent"
        else {"expired", "dispatch", "resident", "capacity", "pressure"}
    )
    for h in run["hints"]:
        p = eligible[h["index"]]
        if (h["group"], h["client"], h["scheduled_ms"]) != (
            p["group"],
            p["client"],
            p["at"] - plan["lead_ms"],
        ) or h["decision"] not in decisions:
            raise ValueError(f"{folder} invalid hint")
        if h["decision"] != "expired" and (
            type(h["selected"]) is not int or h["selected"] not in (0, 1)
        ):
            raise ValueError(f"{folder} invalid plan target")
        if h["decision"] == "dispatch":
            if workers[h["selected"]] != h["worker"]:
                raise ValueError(f"{folder} mismatched warm-up worker")
            if h["output_tokens"] != 1 or h["prompt_tokens"] != prefix + 1:
                raise ValueError(f"{folder} invalid warm-up")
            warm.append(h)
    for worker in workers:
        counters = delta[worker]
        rows = [r for r in run["demand"] + run["pressure"] + warm if r["worker"] == worker]
        if any(value for k, value in counters.items() if k.startswith("lmcache_mp_l2_")):
            raise ValueError(f"{folder} unexpected shared activity")
        if (
            counters.get("vllm:request_success_total", 0) != len(rows)
            or counters.get("vllm:prompt_tokens_total", 0) != sum(r["prompt_tokens"] for r in rows)
            or counters.get("vllm:prefix_cache_hits_total", 0)
            + counters.get("vllm:external_prefix_cache_hits_total", 0)
            != sum(r["cached_tokens"] for r in rows)
        ):
            raise ValueError(f"{folder} worker counters disagree with replies")
    return {k: v for k, v in plan.items() if k not in ("arm", "namespace")}


def summarize(run):
    arm = run["arm"]
    if arm not in ARMS:
        raise ValueError("invalid arm")
    # Use the shared request accounting with its unhinted and gated modes.
    row = base.summarize(dict(run, arm="off" if arm in ARMS[:2] else "adaptive"))
    if row["unknown_cache"]:
        raise ValueError("missing request cache count")
    row["arm"] = arm
    row["held_out_within_150_ms"] = sum(
        r["index"] % 7 == 6 and r["ttft_ms"] <= 150 for r in run["demand"]
    )
    targets = {d["index"]: d.get("selected") for d in run["demand"]}
    plans = [h for h in run["hints"] if h["decision"] != "expired"]
    row["planned"] = len(plans)
    row["plan_matches"] = sum(h["selected"] == targets[h["index"]] for h in plans)
    return row


def compare(root):
    trials = defaultdict(dict)
    plans = {}
    routes = {}
    namespaces = set()
    for path in sorted(root.glob("*/run.json")):
        run = json.loads(path.read_text())
        row = summarize(run)
        plan = check_evidence(path.parent, run)
        key = row["scenario"], row["seed"]
        if row["arm"] in trials[key] or run["namespace"] in namespaces:
            raise ValueError("duplicate arm or namespace")
        namespaces.add(run["namespace"])
        if plans.setdefault(key, plan) != plan:
            raise ValueError("unmatched plans")
        trials[key][row["arm"]] = row
        routes[*key, row["arm"]] = {d["index"]: d["worker"] for d in run["demand"]}
    if not trials or any(set(t) != set(ARMS) for t in trials.values()):
        raise ValueError("all four arms required for each scenario and seed")
    groups, runs, pairs, comparisons = [], [], [], []
    for scenario in sorted({k[0] for k in trials}):
        matched = [trials[k] for k in sorted(trials) if k[0] == scenario]
        for arm in ARMS:
            rows = [trial[arm] for trial in matched]
            runs.extend(rows)
            group = base.reduce_rows(rows)
            for name in ("held_out_within_150_ms", "planned", "plan_matches"):
                group[name] = sum(r[name] for r in rows)
            group["decisions"] = dict(sum((Counter(r["decisions"]) for r in rows), Counter()))
            groups.append(group)
        for baseline, arm in pairwise(ARMS):
            diffs = []
            for trial in matched:
                a, b = trial[baseline], trial[arm]
                diff = dict(scenario=scenario, seed=b["seed"], baseline=baseline, arm=arm)
                prior = routes[scenario, b["seed"], baseline]
                current = routes[scenario, b["seed"], arm]
                diff["changed_routes"] = sum(current[i] != prior[i] for i in prior)
                for k in TIMES + COUNTS:
                    diff[k] = b[k] - a[k] if b[k] is not None else None
                diffs.append(diff)
            pairs.extend(diffs)
            summary = dict(scenario=scenario, baseline=baseline, arm=arm, seeds=len(diffs))
            summary["changed_routes"] = sum(d["changed_routes"] for d in diffs)
            for k in TIMES + COUNTS:
                values = [d[k] for d in diffs]
                summary[k] = None if None in values else (mean if k in TIMES else sum)(values)
            for k in TIMES:
                summary[k + "_regressions"] = sum(d[k] is not None and d[k] > 0 for d in diffs)
            comparisons.append(summary)
    return dict(groups=groups, runs=runs, pairs=pairs, comparisons=comparisons)


def report(summary):
    lines = [
        "# Intent scheduling on two workers",
        "",
        "TTFT uses mean per-seed nearest-rank percentiles in ms. Scheduled TTFT includes "
        "submission lag. Every seventh request is held out. Counts are totals across seeds.",
        "",
        "| Load | Arm | Seeds | Demand A / B | p95 | p99 | Held-out p95 | Scheduled p95 | "
        "≤150 ms | Held-out ≤150 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["groups"]:
        a, b = r["targets"].values()
        lines.append(
            f"| {r['scenario']} | {r['arm']} | {len(r['seeds'])} | {a['demand']} / {b['demand']} | "
            + " | ".join(base.fmt(r[k]) for k in TIMES)
            + f" | {r['within_150_ms']} / {r['demand']} | "
            f"{r['held_out_within_150_ms']} / {r['held_out']} |"
        )
    lines += [
        "",
        "## Matched changes",
        "",
        "Each change subtracts the baseline within a seed. Regression counts show seeds "
        "with strictly higher p95, p99 and held-out p95 respectively.",
        "",
        "| Load | Arm minus baseline | Δ p95 | Δ p99 | Δ held-out p95 | Δ scheduled p95 | "
        "Regressions | Changed routes | Δ ≤150 ms | Δ prefill tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["comparisons"]:
        lines.append(
            f"| {r['scenario']} | {r['arm']} − {r['baseline']} | "
            + " | ".join(base.fmt(r[k]) for k in TIMES)
            + " | "
            + " / ".join(str(r[k + "_regressions"]) for k in TIMES[:3])
            + f" | {r['changed_routes']} | {r['within_150_ms']:+} | {r['total_prefill']:+,} |"
        )
    lines += [
        "",
        "## Preparation and cache evidence",
        "",
        "Prefill counts uncached prompt tokens for demand, pressure and warm-ups. "
        "Primes are excluded. "
        "A timely match requires the warm-up to finish before submission on the same worker "
        "and a full prefix hit on demand. A match alone cannot establish causation.",
        "",
        "| Load | Arm | Plans followed | Full hits | Warm-ups | Timely | Timely matches | "
        "Warm p95 ms | Warm prefill | Total prefill |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["groups"]:
        lines.append(
            f"| {r['scenario']} | {r['arm']} | {r['plan_matches']} / {r['planned']} | "
            f"{r['full_hits']} | {r['dispatched']} | "
            f"{r['timely']} | {r['timely_same_worker_hit']} | {base.fmt(r['warm_p95_ms'])} | "
            f"{r['warm_prefill']:,} | {r['total_prefill']:,} |"
        )
    return "\n".join(lines) + "\n"


def main(root):
    summary = compare(root)
    text = report(summary)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (root / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
