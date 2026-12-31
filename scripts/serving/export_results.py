"""Recheck the 58 A100 trials and export only aggregate, per-trial measurements."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import report_intent
import report_private

from kvcue.serving.plan import ARMS, Plan, schedule
from kvcue.serving.report import read, read_arm

FIELDS = (
    "study scenario seed arm n mean_ms p50_ms p95_ms p99_ms held_out_p95_ms within_150_ms "
    "full_hits routed_A routed_B host_prefetches host_prefetch_matches warmups "
    "warmups_ready timely_matches warmup_full_hits total_prefill slow_full_hits_A "
    "first_pass_hits first_pass_A_in_slowest_five later_p95_ms"
).split()
SEEDS = (67, 68, 69)


def shared(root):
    plan = Plan(**read(root / "study.json")["settings"])
    for scenario in ("cross-client", "busy-owner"):
        for seed in SEEDS:
            trace = schedule(plan, seed, scenario)
            for arm in ARMS:
                path = root / scenario / str(seed) / arm
                row = read_arm(path, arm, trace)
                if (
                    row["errors"]
                    or row["pressure_errors"]
                    or row["warm_outcomes"].get("error")
                    or row["isolation"] != "observed"
                ):
                    raise ValueError(f"Unverified shared trial {path}")
                demand = [json.loads(s) for s in (path / "demand.jsonl").read_text().splitlines()]
                pressure = [
                    json.loads(s) for s in (path / "pressure.jsonl").read_text().splitlines()
                ]
                work = demand + pressure
                if not all(r["prompt_verified"] and r["cached_tokens"] is not None for r in work):
                    raise ValueError(f"Incomplete prompt or cache evidence in {path}")
                # The shared study's host prefetch API submitted no generation jobs.
                counters = row["counters"].values()
                if sum(c["vllm:request_success_total"] for c in counters) != len(work):
                    raise ValueError(f"Unmatched request count in {path}")
                prompts = sum(c["vllm:prompt_tokens_total"] for c in counters)
                yield dict(
                    row,
                    study="shared",
                    n=len(demand),
                    mean_ms=mean(r["ttft_ms"] for r in demand),
                    held_out_p95_ms=row["p95_unhinted_ms"],
                    within_150_ms=sum(r["ttft_ms"] <= 150 for r in demand),
                    full_hits=sum(r["cached_tokens"] >= plan.prefix_tokens for r in demand),
                    routed_A=len(demand) - row["alternate_worker"],
                    routed_B=row["alternate_worker"],
                    host_prefetches=row["warm_outcomes"].get("completed", 0),
                    host_prefetch_matches=row["matched"],
                    total_prefill=int(prompts) - sum(r["cached_tokens"] for r in work),
                )


def worker_private(root, study, report):
    for scenario in ("uneven", "both"):
        seeds = (67,) if study == "intent" and scenario == "both" else SEEDS
        for seed in seeds:
            for arm in report.ARMS:
                path = root / f"{scenario}-{seed}-{arm}"
                data = read(path / "run.json")
                report.check_evidence(path, data)
                row = report.summarize(data)
                if (row["scenario"], row["seed"], row["arm"]) != (scenario, seed, arm):
                    raise ValueError(f"Unexpected trial in {path}")
                prefix = data["prefix_tokens"]
                warm = [h for h in data["hints"] if h["decision"] == "dispatch"]
                ordered = sorted(data["demand"], key=lambda r: r["index"])
                first, later = ordered[:24], ordered[24:]
                if len({r["group"] for r in first}) != 24 or len(later) != 72:
                    raise ValueError(f"Unexpected prefix schedule in {path}")
                slowest = sorted(ordered, key=lambda r: -r["ttft_ms"])[:5]
                yield dict(
                    row,
                    study=study,
                    n=row["demand"],
                    mean_ms=mean(r["ttft_ms"] for r in ordered),
                    routed_A=row["workers"]["A"]["demand"],
                    routed_B=row["workers"]["B"]["demand"],
                    warmups=row["dispatched"],
                    warmups_ready=row["timely"],
                    timely_matches=row["timely_same_worker_hit"],
                    warmup_full_hits=sum(h["cached_tokens"] >= prefix for h in warm),
                    first_pass_hits=sum(r["cached_tokens"] >= prefix for r in first),
                    first_pass_A_in_slowest_five=sum(
                        r["index"] < 24 and r["worker"] == data["workers"][0] for r in slowest
                    ),
                    later_p95_ms=report_private.percentile(r["ttft_ms"] for r in later),
                    slow_full_hits_A=sum(
                        r["worker"] == data["workers"][0]
                        and r["cached_tokens"] >= prefix
                        and r["ttft_ms"] > 150
                        for r in data["demand"]
                    ),
                )


def export(runs, out):
    rows = [
        *shared(runs / "a100-local/gpu-paired"),
        *worker_private(runs / "a100-private/measurements", "private", report_private),
        *worker_private(runs / "a100-intent/measurements", "intent", report_intent),
    ]
    if len(rows) != 58 or any(r["routed_A"] + r["routed_B"] != r["n"] for r in rows):
        raise ValueError("Incomplete A100 trials")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for row in rows:
            writer.writerow(
                round(v, 6) if isinstance(v, float) else v for v in map(row.get, FIELDS)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("docs/data/a100.csv"))
    args = parser.parse_args()
    export(args.runs, args.out)
