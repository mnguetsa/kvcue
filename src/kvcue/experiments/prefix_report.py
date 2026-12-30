"""Audit native demand and compare client prefetch against matched routing and prediction."""

import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.adapters.blis_transfer import TRANSFER_VERSION
from kvcue.experiments.paired import measure, paired_plot
from kvcue.experiments.prefix_study import (
    BLOCK,
    HOST_MIB,
    LIMITS,
    POLICIES,
    PrefixPlan,
    case_path,
    policy_trace,
    prefill_cost,
    settings,
)
from kvcue.experiments.prefix_workload import LEAD_MS, workload
from kvcue.experiments.reporting import Report
from kvcue.report import load_report


def _check(report: Report, plan: PrefixPlan, policy: str, cost: int, path: Path):
    backend = report.summary["backend"]
    if (
        report.metrics["completed"] != plan.requests
        or backend["workers"] != 2
        or backend["block_tokens"] != BLOCK
        or report.routing != Routing("cache-aware").summary("routed.yaml")
    ):
        raise ValueError(f"{path} changed routing, worker settings or completed demand")
    if policy == "local":
        if report.shared:
            raise ValueError(f"{path} enabled shared storage")
    else:
        config = asdict(SharedConfig(plan.shared_mib, HOST_MIB))
        if (
            any(report.shared.get(k) != v for k, v in config.items())
            or report.shared["peak_bytes"] > plan.shared_mib * MIB
        ):
            raise ValueError(f"{path} changed shared storage")
    p = report.prefetch
    if policy in ("local", "shared"):
        if p:
            raise ValueError(f"{path} used hints in a control")
        return
    if (
        p.get("version") != TRANSFER_VERSION
        or p["limits"] != asdict(LIMITS)
        or p["signals"] != len(report.trace.hints)
        or p["mode"] != ("adaptive" if policy == "adaptive" else "transfer")
        or p.get("signal_source", "client") != ("server" if policy == "server" else "client")
        or p.get("recompute_us_per_block") != (cost if policy == "cost" else None)
        or p["expected_lead_ms"] != (LEAD_MS if policy in ("cost", "adaptive") else None)
    ):
        raise ValueError(f"{path} changed the prediction or admission settings")


def _signals(report: Report) -> dict:
    trace = report.trace
    hints = trace.hints if report.prefetch else ()
    linked = [h for h in hints if h.request_id is not None]
    correct = [
        h
        for h in linked
        if trace.prefix_label(trace.requests[h.source_id])
        == trace.prefix_label(trace.requests[h.request_id])
    ]
    decisions = report.prefetch.get("decisions", {})
    return {
        "linked": len(linked),
        "correct": len(correct),
        "cancel_signals": sum(h.cancel_us is not None for h in hints),
        "cancelled_transfers": report.prefetch.get("outcomes", {}).get("cancelled", 0),
        "mean_lead_us": mean(trace.requests[h.request_id].arrival_us - h.arrival_us for h in linked)
        if linked
        else None,
        "worker_capacity_skips": decisions.get("worker_capacity", 0),
        "headroom_skips": decisions.get("headroom", 0),
        "short_lead_skips": decisions.get("short_lead", 0),
        "read_cost_skips": decisions.get("read_cost", 0),
    }


def collect(root: Path, plan: PrefixPlan) -> list[dict]:
    costs = {n: prefill_cost(root, n) for n in plan.lengths}
    scenario = (root / "config/scenario.yaml").read_bytes()
    identity = None
    records = []
    quarter = max(1, plan.requests // 4)
    for seed in plan.seeds:
        for profile, spacing, tokens in plan.cases():
            trace = workload(seed, plan.requests, tokens, spacing, profile)
            case = case_path(seed, profile, spacing, tokens)
            reports = {}
            reference = root / case / "shared/raw"
            for policy in POLICIES:
                path = root / case / policy
                report = load_report(path)
                _check(report, plan, policy, costs[tokens], path)
                if report.trace != policy_trace(trace, policy):
                    raise ValueError(f"{path} changed workload or signal schedule")
                # Server hints differ by design. Both the native demand rows and the
                # picker must still be identical, even for the local control.
                files = ["trace.csv", "picker.yaml"]
                if policy != "local":
                    files.extend(["routed.yaml", "trace.yaml"])
                if any(
                    (path / "raw" / f).read_bytes() != (reference / f).read_bytes() for f in files
                ):
                    raise ValueError(f"{path} changed native demand or router")
                backend = report.summary["backend"]
                common = {k: v for k, v in backend.items() if k not in ("prefetch", "shared")}
                if identity is None:
                    identity = common
                if common != identity or (path / "raw/scenario.yaml").read_bytes() != scenario:
                    raise ValueError(f"{path} changed engine or scenario")
                reports[policy] = report
            for policy, report in reports.items():
                relative = case / policy
                control = reports["shared"] if report.prefetch else None
                p95 = report.metrics["ttft_us"]["p95"]
                records.append(
                    {
                        "seed": seed,
                        "profile": profile,
                        "spacing": spacing,
                        "tokens": tokens,
                        "policy": policy,
                        "run": str(relative),
                        "shared_mib": report.shared.get("shared_mib", 0),
                        "recompute_us_per_block": report.prefetch.get("recompute_us_per_block"),
                        "mean_ttft_us": mean(r.ttft_us for r in report.rows),
                        "mean_wait_us": mean(r.scheduling_delay_us for r in report.rows),
                        "published_bytes": report.shared.get("published_bytes", 0),
                        "early_wait_us": mean(r.scheduling_delay_us for r in report.rows[:quarter]),
                        "late_wait_us": mean(r.scheduling_delay_us for r in report.rows[-quarter:]),
                        **measure(report, root / relative, control),
                        **_signals(report),
                        **{
                            f"vs_{v}_us": p95 - reports[v].metrics["ttft_us"]["p95"]
                            for v in ("local", "shared", "server", "direct")
                        },
                    }
                )
    return records


def render(plan: PrefixPlan, records: list[dict]) -> tuple[str, str]:
    groups = defaultdict(list)
    for r in records:
        groups[r["profile"], r["spacing"], r["tokens"], r["policy"]].append(r)
    head = "| Profile | Spacing | Tokens |"
    bar = "|:---|---:|---:|"
    latency = [
        "## Mean per-seed p95 TTFT in milliseconds",
        "",
        "All six policies use cache-aware routing. Local and Shared ignore signals. "
        "Direct and Adaptive use client hints. Server predicts the next turn from prior "
        "arrivals and reuses the direct admission rule. Cost adds a calibrated prefill "
        "estimate to direct admission. Lower times are better.",
        "",
        head + " Local | Shared | Direct | Adaptive | Server | Cost |",
        bar + "---:|" * 6,
    ]
    paired = [
        "## Direct client reads compared with controls",
        "",
        "Each cell shows mean change in p95 ms, the observed range and the number of faster "
        "seeds. Negative changes favor client hints. The workloads are paired by seed.",
        "",
        head + " vs Local | vs Shared | vs Server |",
        bar + "---:|" * 3,
    ]
    resources = [
        "## Work and traffic",
        "",
        "Each column averages per-replay measurements. Wait is the mean time before "
        "the first scheduled batch, included in TTFT. Shared reads include speculative work. "
        "Write MiB counts scheduled traffic. Published MiB counts blocks newly added "
        "to the store, including any reinserted after eviction.",
        "",
        head + " Policy | Mean wait ms | Mean TTFT ms | p99 ms | Uncached tokens | "
        "Read MiB | Write MiB | Published MiB |",
        bar + ":---|" + "---:|" * 7,
    ]
    signals = [
        "## Speculative reads and matches",
        "",
        "Counts are totals across seeds. A match requires full local reuse on the "
        "prepared worker. New matches lacked a full local prefix in Shared. "
        "Cross-client matches read KV published by another client. Shorter queue counts "
        "matches where the source worker held the prefix and had more waiting requests "
        "than the target at dispatch. These subsets can overlap.",
        "",
        head + " Policy | Signals | Reads started | Matches | New | Cross-client | Shorter queue |",
        bar + ":---|" + "---:|" * 6,
    ]
    pressure = [
        "## Time before the first scheduled batch",
        "",
        "Mean wait in milliseconds for the first and last quarters of arrivals. "
        "A large increase warns that the queue may still be growing when arrivals stop. "
        "The interval includes waiting for KV transfers.",
        "",
        head + " Local | Shared | Direct |",
        bar + "---:|" * 3,
    ]
    charts = []
    for profile, spacing, tokens in plan.cases():
        series = []
        for policy in ("direct", "adaptive"):
            series.append(
                [
                    100 * r["vs_shared_us"] / (r["p95_us"] - r["vs_shared_us"])
                    for r in groups[profile, spacing, tokens, policy]
                ]
            )
        charts.append((f"{profile} {spacing}× {tokens}", *series))
        label = f"| {profile} | {spacing}× | {tokens} |"
        times = []
        for policy in POLICIES:
            rows = groups[profile, spacing, tokens, policy]
            if [r["seed"] for r in rows] != list(plan.seeds):
                raise ValueError(f"unpaired results for {label} {policy}")
            times.append(mean(r["p95_us"] for r in rows) / 1000)
            resources.append(
                label
                + f" {policy} |"
                + f" {mean(r['mean_wait_us'] for r in rows) / 1000:,.3f} |"
                + f" {mean(r['mean_ttft_us'] for r in rows) / 1000:,.3f} |"
                + f" {mean(r['p99_us'] for r in rows) / 1000:,.3f} |"
                + f" {mean(r['uncached_prompt_tokens'] for r in rows):,.1f} |"
                + f" {mean(r['read_bytes'] for r in rows) / MIB:,.1f} |"
                + f" {mean(r['store_bytes'] for r in rows) / MIB:,.1f} |"
                + f" {mean(r['published_bytes'] for r in rows) / MIB:,.1f} |"
            )
            if policy not in ("local", "shared"):
                keys = (
                    "signals",
                    "dispatched",
                    "local_matches",
                    "new_local_matches",
                    "cross_client_matches",
                    "longer_queue_matches",
                )
                counts = "".join(f" {sum(r[k] for r in rows):,} |" for k in keys)
                signals.append(f"{label} {policy} |{counts}")
        latency.append(label + "".join(f" {v:,.3f} |" for v in times))
        waits = []
        for policy in ("local", "shared", "direct"):
            rows = groups[profile, spacing, tokens, policy]
            early = mean(r["early_wait_us"] for r in rows) / 1000
            late = mean(r["late_wait_us"] for r in rows) / 1000
            waits.append(f" {early:,.1f} → {late:,.1f} |")
        pressure.append(label + "".join(waits))
        direct = groups[profile, spacing, tokens, "direct"]
        changes = []
        for other in ("local", "shared", "server"):
            diffs = [r[f"vs_{other}_us"] / 1000 for r in direct]
            spread = f" [{min(diffs):+.3f}, {max(diffs):+.3f}]" if len(diffs) > 1 else ""
            changes.append(
                f" {mean(diffs):+.3f}{spread} · {sum(d < 0 for d in diffs)}/{len(diffs)} |"
            )
        paired.append(label + "".join(changes))
    text = "\n".join(
        [
            "# KVCue prefix study · simulated demand",
            "",
            f"{len(records)} replays · {plan.requests} requests per replay · "
            f"{plan.shared_mib:,} MiB shared · seeds {', '.join(map(str, plan.seeds))}.",
            "",
            "[Study plan](plan.json) · [Per-run data](results.csv)",
            "",
            "Spacing multiplies arrival times. A 6× run offers one sixth the request rate. "
            "Time to first token (TTFT) starts at final submission. Compare policies within a row. "
            "A growing queue can dominate TTFT under overload.",
            "",
            *latency,
            "",
            "The chart shows per-seed percentage changes against Shared. "
            "D2 is Direct and D3 is Adaptive. Labels give profile, spacing and prefix tokens.",
            "",
            "![Change in p95 relative to shared routing](paired.svg)",
            "",
            *paired,
            "",
            *pressure,
            "",
            *resources,
            "",
            *signals,
            "",
            "## Calibration",
            "",
            *[f"- [{t} tokens](calibration/{t}/report.md)" for t in plan.lengths],
            "",
            "## Individual reports",
            "",
            *[f"- [{r['run']}]({r['run']}/report.md)" for r in records],
            "",
        ]
    )
    return text, paired_plot(charts, "%")


def summarize(root: Path) -> str:
    saved = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    if any(saved.get(k) != v for k, v in settings().items()):
        raise ValueError("incompatible prefix study plan")
    plan = PrefixPlan(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in saved["plan"].items()}
    )
    records = collect(root, plan)
    report, plot = render(plan, records)
    with (root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (root / "paired.svg").write_text(plot, encoding="utf-8")
    (root / "report.md").write_text(report, encoding="utf-8")
    return report
