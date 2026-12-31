"""Replay the full Qwen arrival stream and report long-history follow-ups."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, replace
from io import StringIO
from math import ceil
from pathlib import Path
from random import Random
from statistics import fmean

import fetch_qwen_trace as source
from trace_replay import POLICIES, run
from trace_workload import Options, history_size, load, signals

REFERENCE = Options()
SEEDS = range(170, 180)
LONG_HISTORY = 7680
LENGTHS = (1024, 4096, LONG_HISTORY, 8192, 16384, 32768)
SWEEPS = {
    "workers": (24, 12, 8, 6),
    "clients": (10, 50, 500),
    "capacity": (112640, 450560, 200_000_000),
    "lead_ms": (100, 250, 500, 3000, 10000, 15000),
    "accuracy": (0.5, 0.7, 1.0),
    "abandonment": (0.0, 0.3),
    "min_missing": (1024, 7680, 8192, 16384, 32768),
    "ms_per_prompt": (0.0075, 0.030),
    "ms_per_output": (11, 33),
}


def percentile_rank(p, count):
    """One-based nearest rank, including fractional bootstrap percentiles."""
    return ceil(p * count / 100)


def pct(values, p):
    return sorted(values)[percentile_rank(p, len(values)) - 1]


def latency(values):
    ordered = sorted(values)
    return {
        "mean": fmean(ordered),
        **{f"p{p}": ordered[percentile_rank(p, len(ordered)) - 1] for p in (50, 95, 99)},
    }


def describe(turns, history):
    gaps = [t.at - turns[t.parent].at for t in turns if t.parent >= 0]
    return dict(
        requests=len(turns),
        followups=len(gaps),
        roots=len(turns) - len(gaps),
        median_gap_ms=pct(gaps, 50),
        duration_s=(turns[-1].at - turns[0].at) / 1000,
        at_least={k: sum(size >= k for size in history) for k in LENGTHS},
        prompt_tokens=sum(t.prompt for t in turns),
        output_tokens=sum(t.output for t in turns),
    )


def baseline_states(turns, history, base):
    counts = Counter()
    for i, t in enumerate(turns):
        if not history[i]:
            continue
        if base.finished[t.parent] > t.at:
            state = "parent_in_flight"
        elif not base.hits[i]:
            state = "evicted"
        elif base.hits[i] < history[i]:
            state = "partial"
        else:
            state = "resident"
        counts[state] += 1
        if history[i] >= LONG_HISTORY:
            counts["long_" + state] += 1
    return counts


def measure(turns, opt, policy, result, base, cohorts):
    costs = result.costs
    sent = result.signals["sent"]
    ready = {i for i, at in result.ready.items() if at <= turns[i].at}
    increased = [i for i in ready if result.hits[i] > base.hits[i]]
    omitted = result.ttft[6::7]
    summary = dict(
        policy=policy,
        cohorts={
            name: dict(n=len(indices), **latency([result.ttft[i] for i in indices]))
            for name, indices in cohorts.items()
            if indices
        },
        **latency(result.ttft),
        held_p95=pct(omitted, 95),
        held_count=len(omitted),
        within_150=sum(t <= 150 for t in result.ttft),
        prefill=costs["demand_prefill"] + costs["warm_prefill"],
        warm_prefill=costs["warm_prefill"],
        incorrect_prefill=costs["wrong_prefill"] + costs["abandoned_prefill"],
        slot_ms=costs["slot_ms"],
        warm_slot_ms=costs["warm_slot_ms"],
        slot_load=costs["slot_ms"] / (opt.workers * opt.slots * turns[-1].at),
        drain_ms=max(result.finished) - turns[-1].at,
        completed_per_s=len(turns) * 1000 / (max(result.finished) - turns[0].at),
        warmups=sent,
        ready=len(ready) if policy in ("always", "selective") else None,
        more_reuse=len(increased) if policy in ("always", "selective") else None,
        saved_ms_at_more_reuse=(
            fmean(base.ttft[i] - result.ttft[i] for i in increased) if increased else None
        ),
        helped=sum(x < y for x, y in zip(result.ttft, base.ttft, strict=True)),
        hurt=sum(x > y for x, y in zip(result.ttft, base.ttft, strict=True)),
        signals=result.signals,
    )
    return summary


def paired(turns, history, opt, policies):
    hints = signals(turns, opt)
    base = run(turns, opt, hints, "off")
    # Freeze cohorts using only the recorded history and no-hint run. Selecting
    # successful warm-ups would omit the missed and mistimed opportunities.
    long = [i for i, size in enumerate(history) if size >= LONG_HISTORY]
    cohorts = dict(
        long=long,
        long_evicted=[
            i for i in long if not base.hits[i] and base.finished[turns[i].parent] <= turns[i].at
        ],
    )
    rows = {"off": measure(turns, opt, "off", base, base, cohorts)}
    for arm in policies:
        if arm == "off":
            continue
        result = run(turns, opt, hints, arm)
        row = rows[arm] = measure(turns, opt, arm, result, base, cohorts)
        for name, cohort in row["cohorts"].items():
            ref = rows["off"]["cohorts"][name]
            for key in ("mean", "p95"):
                cohort[key + "_pct"] = (cohort[key] / ref[key] - 1) * 100
        for k in ("mean", "p95", "held_p95", "prefill", "completed_per_s", "slot_ms"):
            row[k + "_pct"] = (row[k] / rows["off"][k] - 1) * 100
    return dict(
        settings=asdict(opt), baseline_cache=baseline_states(turns, history, base), arms=rows
    )


def interval(changes):
    """Bootstrap across paired scenario seeds, conditional on this single fixed trace."""
    rng = Random(617)
    means = [fmean(rng.choices(changes, k=len(changes))) for _ in range(2000)]
    return [pct(means, 2.5), pct(means, 97.5)]


def paired_csv(data):
    """Export only matched long-history results from each reference seed."""
    output = StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "seed",
            "cohort",
            "followups",
            "off_mean_ms",
            "selective_mean_ms",
            "mean_change_pct",
            "off_p95_ms",
            "selective_p95_ms",
            "p95_change_pct",
        ]
    )
    for trial in data["reference"]:
        for name in ("long", "long_evicted"):
            baseline = trial["arms"]["off"]["cohorts"].get(name)
            selective = trial["arms"]["selective"]["cohorts"].get(name)
            if baseline is None and selective is None:
                continue
            if not baseline or not selective or baseline["n"] != selective["n"]:
                raise ValueError("Expected matched long-history follow-ups")
            writer.writerow(
                [trial["settings"]["seed"], name, baseline["n"]]
                + [
                    f"{value:.6f}"
                    for field in ("mean", "p95")
                    for value in (baseline[field], selective[field], selective[field + "_pct"])
                ]
            )
    return output.getvalue()


def report(data):
    """Keep the original queue and eviction history, score only long follow-ups."""
    trace = data["trace"]
    if (data["source"], data["sha256"], trace["requests"]) != (
        source.URL,
        source.SHA256,
        source.ROWS,
    ):
        raise ValueError("Expected a summary for the pinned Qwen Trace A")
    runs = data["reference"]
    if not runs:
        raise ValueError("No reference runs in summary")
    settings = runs[0]["settings"]
    seeds = [r["settings"]["seed"] for r in runs]
    seed_label = f"seeds {seeds[0]}–{seeds[-1]}" if len(seeds) > 1 else f"seed {seeds[0]}"

    def avg(rows, field):
        return fmean(r[field] for r in rows)

    def change(rows, field):
        values = [r[field + "_pct"] for r in rows]
        result = f"{fmean(values):+.2f}%"
        if len(values) > 1:
            low, high = interval(values)
            result += f" [{low:+.2f}, {high:+.2f}]"
        return result

    selected = [r["arms"]["selective"]["cohorts"]["long"] for r in runs]
    lines = [
        "# Qwen Trace A · Long-history follow-ups",
        "",
        "Selective prefetching changed mean time to first token (TTFT) by "
        f"**{avg(selected, 'mean_pct'):+.2f}%** and p95 by **{avg(selected, 'p95_pct'):+.2f}%** "
        f"across {selected[0]['n']:,} long-history follow-ups.",
        "",
        f"This CPU simulation replayed [Trace A]({data['source']}) in full to preserve queues "
        f"and eviction. Only follow-ups sharing at least {LONG_HISTORY:,} input tokens with the "
        "previous turn in complete blocks count here. All policies score the same requests, "
        "including those without hints. The evicted subset requires a completed previous turn "
        "and zero reused tokens in the no-hint run.",
        "",
        "## Selective prefetching versus no hints",
        "",
        "| Follow-ups | Count per run | Mean off | Mean selective | Mean change | p95 change |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("long", "All long histories"), ("long_evicted", "Fully evicted subset")):
        pairs = [
            (r["arms"]["off"]["cohorts"][key], r["arms"]["selective"]["cohorts"][key])
            for r in runs
            if key in r["arms"]["off"]["cohorts"]
        ]
        if not pairs:
            continue
        baseline, rows = zip(*pairs, strict=True)
        count = f"{avg(rows, 'n'):,.1f}".removesuffix(".0")
        lines.append(
            f"| {label} | {count} | {avg(baseline, 'mean'):.2f} ms | "
            f"{avg(rows, 'mean'):.2f} ms | {change(rows, 'mean')} | {change(rows, 'p95')} |"
        )
    lines += [
        "",
        f"Values average paired runs on one trace ({seed_label}). Each percentage is calculated "
        "within a seed before averaging. Negative changes mean shorter waits. "
        + (
            "Brackets give 95% bootstrap intervals across seeds."
            if len(seeds) > 1
            else "One quick run cannot estimate uncertainty."
        ),
        "",
        "## Policies on all long histories",
        "",
        "| Policy | Mean TTFT | p50 | p95 | p99 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in POLICIES:
        rows = [r["arms"][name]["cohorts"]["long"] for r in runs]
        times = " | ".join(f"{avg(rows, k):.2f} ms" for k in ("mean", "p50", "p95", "p99"))
        lines.append(f"| {name} | {times} |")
    lines += [
        "",
        f"The model uses {settings['workers']} workers with {settings['slots']} slots and "
        f"{settings['capacity']:,} private cache tokens each. It assigns conversations to "
        f"{settings['clients']} synthetic clients and assumes {settings['lead_ms']:,} ms of "
        f"notice, {settings['accuracy']:.0%} hint accuracy and {settings['abandonment']:.0%} "
        "abandoned starts. Every seventh request has no linked signal.",
        "",
        "Always prepares every available hinted history. Selective reserves a slot for demand "
        f"and requires at least {settings['min_missing']:,} missing tokens. Timer applies the "
        "same checks 110 seconds after each submission if the history is still current.",
    ]
    if data["sensitivity"]:
        lines += [
            "",
            "## Sensitivity on all long histories",
            "",
            "Each row varies one setting and compares selective with off over three seeds.",
            "",
            "| Setting | Mean TTFT change | p95 change |",
            "| --- | ---: | ---: |",
        ]
        for key, sweep in data["sensitivity"].items():
            rows = [r["arms"]["selective"]["cohorts"]["long"] for r in sweep]
            lines.append(
                f"| {key} | {avg(rows, 'mean_pct'):+.2f}% | {avg(rows, 'p95_pct'):+.2f}% |"
            )
    lines += ["", "[Long-history measurements by seed](qwen-long.csv)"]
    return "\n".join(lines) + "\n"


def study(out, quick):
    source.verify(source.TRACE)
    turns = load(source.TRACE)
    history = [history_size(turns, t) for t in turns]
    out.mkdir(parents=True, exist_ok=False)
    data = dict(
        source=source.URL,
        sha256=source.SHA256,
        trace=describe(turns, history),
        reference=[],
        sensitivity={},
    )
    for seed in SEEDS[:1] if quick else SEEDS:
        row = paired(turns, history, replace(REFERENCE, seed=seed), POLICIES)
        data["reference"].append(row)
        print(f"Completed paired reference seed {seed}", flush=True)
    (out / "reference.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if not quick:
        for field, values in SWEEPS.items():
            for value in values:
                key = f"{field}={value}"
                data["sensitivity"][key] = [
                    paired(
                        turns,
                        history,
                        replace(REFERENCE, seed=seed, **{field: value}),
                        ("selective",),
                    )
                    for seed in SEEDS[:3]
                ]
                print(f"Completed {key}", flush=True)
    (out / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/qwen"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="one seed without sensitivity sweeps")
    mode.add_argument("--report-only", action="store_true", help="read summary.json under --out")
    args = parser.parse_args()
    try:
        if args.report_only:
            data = json.loads((args.out / "summary.json").read_text())
        else:
            data = study(args.out, args.quick)
        rendered = report(data)
        (args.out / "qwen-long.csv").write_text(paired_csv(data), encoding="utf-8")
        path = args.out / "report.md"
        path.write_text(rendered, encoding="utf-8")
        print(f"Report saved to {path}")
    except FileExistsError:
        parser.error("Choose a fresh --out directory or pass --report-only")
    except FileNotFoundError as exc:
        if not args.report_only and not source.TRACE.exists():
            parser.error("Run python3 benchmarks/fetch_qwen_trace.py first")
        parser.error(str(exc))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
