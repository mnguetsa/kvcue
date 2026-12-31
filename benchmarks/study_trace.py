"""Replay the pinned Qwen consumer trace locally. Save aggregate evidence only."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from math import ceil
from pathlib import Path
from random import Random
from statistics import fmean

import fetch_qwen_trace as source
from trace_replay import POLICIES, run
from trace_workload import Options, history_size, load, signals

REFERENCE = Options()
SEEDS = range(170, 180)
LENGTHS = (1024, 4096, 7680, 8192, 16384, 32768)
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
        if history[i] >= 7680:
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
    long = [i for i, size in enumerate(history) if size >= 7680]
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


def report(data):
    """Render saved aggregate measurements without reading the raw trace."""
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
    arms = {name: [r["arms"][name] for r in runs] for name in POLICIES}
    selected = arms["selective"]

    def avg(rows, field):
        return fmean(r[field] for r in rows)

    def change(rows, field):
        values = [r[field + "_pct"] for r in rows]
        result = f"{fmean(values):+.2f}%"
        if len(values) > 1:
            low, high = interval(values)
            result += f" [{low:+.2f}, {high:+.2f}]"
        return result

    lines = [
        "# Qwen Trace A · private cache replay",
        "",
        "In this CPU simulation, **selective warming** changed mean time to first token (TTFT) by "
        f"{avg(selected, 'mean_pct'):+.2f}% and p95 by {avg(selected, 'p95_pct'):+.2f}% "
        f"across all {trace['requests']:,} requests.",
        "",
        f"[Trace A]({data['source']}) covers {trace['duration_s'] / 3600:.2f} hours, "
        f"{trace['roots']:,} roots and {trace['followups']:,} follow-ups. "
        f"The median gap between parent and child submissions was "
        f"{trace['median_gap_ms'] / 1000:.3f} s. Typing starts are synthetic.",
        "",
        "## Matched demand",
        "",
        f"Each policy replays the same arrivals and token counts on {settings['workers']} "
        f"workers with {settings['slots']} first-come, first-served slots and "
        f"{settings['capacity']:,} private cache tokens each. A session stays on one worker. "
        f"The model charges {settings['ms_per_prompt']} ms per uncached prompt token and "
        f"{settings['ms_per_output']} ms per generated token after the first. "
        f"Values average per-run statistics for {seed_label}.",
        "",
        "| Policy | Mean ms | p95 ms | p99 ms | Within 150 ms | Warm-ups | Prefill change |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, rows in arms.items():
        cost = f"{avg(rows, 'prefill_pct'):+.2f}%" if name != "off" else "baseline"
        lines.append(
            f"| {name} | {avg(rows, 'mean'):.2f} | {avg(rows, 'p95'):.2f} | "
            f"{avg(rows, 'p99'):.2f} | {avg(rows, 'within_150') / trace['requests']:.2%} | "
            f"{avg(rows, 'warmups'):,.1f} | {cost} |"
        )
    lines += [
        "",
        f"The model assigns sessions to {settings['clients']} synthetic clients. It assumes "
        f"{settings['lead_ms']:,} ms of notice, {settings['accuracy']:.0%} hint accuracy "
        f"and {settings['abandonment']:.0%} abandoned starts. Every seventh request "
        f"({selected[0]['held_count']:,}) has no linked signal.",
        "",
        "The always policy prepares each available hinted history. Selective warming "
        f"reserves a slot for demand and requires at least {settings['min_missing']:,} "
        "missing tokens. The timer checks for the same conditions 110 s after each "
        "submission if the history is still current.",
        "",
        f"Selective completed {avg(selected, 'ready'):,.1f} correct warm-ups in time per run. "
        f"{avg(selected, 'more_reuse'):,.1f} increased reuse over the baseline. "
        f"Wrong and abandoned hints consumed {avg(selected, 'incorrect_prefill'):,.0f} "
        "uncached prompt tokens per run.",
        "",
        "## Selective versus off",
        "",
        "Each change averages within-seed percentages. Negative values mean shorter waits. "
        + (
            "Brackets give 95% bootstrap intervals over paired seeds on this one trace."
            if len(seeds) > 1
            else "One quick run cannot estimate uncertainty."
        ),
        "",
        "| Cohort | Requests per run | Mean TTFT change | p95 change |",
        "| --- | ---: | ---: | ---: |",
        f"| All | {trace['requests']:,} | {change(selected, 'mean')} | {change(selected, 'p95')} |",
    ]
    for key, label in (("long", "≥7,680 history tokens"), ("long_evicted", "Long and evicted")):
        rows = [r["cohorts"][key] for r in selected]
        lines.append(
            f"| {label} | {avg(rows, 'n'):,.1f} | {change(rows, 'mean')} | {change(rows, 'p95')} |"
        )
    lines += [
        "",
        "Evicted means the parent finished by submission but the no-hint run reused zero "
        "tokens. Both policies use the same cohort, including requests without hints.",
        "",
        "### Cost and service checks",
        "",
        "| Metric | Change | Proposed limit |",
        "| --- | ---: | ---: |",
        f"| Held-out p95 | {change(selected, 'held_p95')} | ≤ +5% |",
        f"| Total prefill tokens | {change(selected, 'prefill')} | ≤ +5% |",
        f"| Occupied slot time | {change(selected, 'slot_ms')} | ≤ +5% |",
        f"| Completed requests per second | {change(selected, 'completed_per_s')} | ≥ −3% |",
        "",
        "The proposed benefit targets are 10% lower overall mean and p95 TTFT and 30% "
        "lower mean for long evicted histories. Prefill and slot time approximate work. "
        "Completion rate includes draining the last requests under fixed arrivals. "
        "Production readiness still requires real client timing, sustained GPU load, "
        "throughput and failure testing.",
    ]
    if data["sensitivity"]:
        lines += [
            "",
            "## One setting at a time",
            "",
            "Selective versus off, paired across the first three seeds at each setting.",
            "",
            "| Setting | Mean | p95 | Held-out p95 | Prefill |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for key, sweep in data["sensitivity"].items():
            rows = [r["arms"]["selective"] for r in sweep]
            fields = ("mean_pct", "p95_pct", "held_p95_pct", "prefill_pct")
            changes = " | ".join(f"{avg(rows, k):+.2f}%" for k in fields)
            lines.append(f"| `{key}` | {changes} |")
    lines += ["", "[Aggregate inputs and results](summary.json)"]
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
        path = args.out / "report.md"
        path.write_text(report(data), encoding="utf-8")
        print(f"Report saved to {path}")
    except FileExistsError:
        parser.error("Choose a fresh --out directory or pass --report-only")
    except FileNotFoundError as exc:
        if not args.report_only and not source.TRACE.exists():
            parser.error("Run python3 benchmarks/fetch_qwen_trace.py first")
        parser.error(str(exc))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
