"""Validate matched capacity replays and measure demand separately from preparation."""

import csv
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.experiments.capacity import (
    CLIENTS,
    LEAD_MS,
    WORKERS,
    Plan,
    Variant,
    folder,
)
from kvcue.experiments.paired import TTFT_TARGET_MS, measure, paired_plot
from kvcue.experiments.reporting import Report
from kvcue.experiments.workload import generate_clients
from kvcue.report import load_report


def _demand(path: Path, count: int) -> list[dict]:
    # Warm-ups have IDs above the demand range and can interleave with it.
    with (path / "raw/trace.csv").open(newline="", encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if int(r["request_id"]) < count]


def _check_settings(report: Report, mib: int, variant: Variant, path: Path) -> None:
    p, s = report.prefetch, report.shared
    mode = p.get("mode", "warmup") if p else "off"
    if (
        report.routing != Routing(variant.routing).summary(report.routing["scenario"])
        or mode != variant.preparation
        or (mode == "adaptive" and p["expected_lead_ms"] != LEAD_MS)
        or report.summary["backend"]["workers"] != WORKERS
    ):
        raise ValueError(f"{path} changed the policy or workers")
    if mib:
        expected = asdict(SharedConfig(shared_mib=mib))
        if any(s.get(k) != v for k, v in expected.items()) or s["peak_bytes"] > mib * MIB:
            raise ValueError(f"{path} violates the shared storage configuration")
    elif s:
        raise ValueError(f"{path} unexpectedly enabled shared storage")


def collect(root: Path, plan: Plan) -> list[dict]:
    records = []
    baseline = None
    for seed in plan.seeds:
        trace = generate_clients(seed, plan.requests, CLIENTS, LEAD_MS)
        reference = None
        controls = {}
        for mib, variant in plan.cases():
            relative = folder(seed, mib, variant.name)
            path = root / relative
            report = load_report(path)
            _check_settings(report, mib, variant, path)
            demand = _demand(path, plan.requests)
            if reference is None:
                reference = demand
            if (
                len(demand) != plan.requests
                or demand != reference
                or report.trace != trace
                or report.metrics["completed"] != plan.requests
            ):
                raise ValueError(f"{path} changed the trace or lost demand")
            backend = report.summary["backend"]
            settings = {
                k: v for k, v in backend.items() if k not in ("routing", "shared", "prefetch")
            }
            identity = (settings, (path / "raw/scenario.yaml").read_bytes())
            if baseline is None:
                baseline = identity
            elif baseline != identity:
                raise ValueError(f"{path} changed the engine or scenario")
            if not variant.control:
                controls[mib, variant.name] = report
            control = controls[mib, variant.control] if variant.control else None
            records.append(
                {
                    "seed": seed,
                    "shared_mib": mib,
                    "variant": variant.name,
                    "control": variant.control,
                    "run": str(relative),
                    **measure(report, path, control),
                }
            )
    return records


def _render(plan: Plan, groups: dict, records: list[dict]) -> str:
    performance = [
        "## Demand and resource use",
        "",
        "Means across seeds. TTFT uses nearest ranks within each run. Prompt counts separate "
        "uncached demand from computed tokens in completed warm-ups. Reads include preparation. "
        f"On-time demand has TTFT ≤ {TTFT_TARGET_MS} ms, an illustrative target. Both rates "
        "use first arrival to last demand completion.",
        "",
        "| MiB | Policy | p50 ms | p95 ms | p99 ms | Uncached | Warm-up | Read MiB | "
        "Write MiB | Req/s | On time/s |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    paired = [
        "## Change from the same seed, router and capacity with hints off",
        "",
        "Negative p95 changes mean faster demand. Ranges show observed seed variation. "
        "The local token change includes all requests, including losses elsewhere.",
        "",
        "| MiB | Policy | Control | Mean Δ p95 ms | Min to max ms | Faster seeds | "
        "Mean Δ local tokens |",
        "|---:|:---|:---|---:|---:|---:|---:|",
    ]
    direct = [
        "## Direct reads across all seeds",
        "",
        "A target **needs blocks** when it lacks part of the prefix. The store is "
        "**available** when it has every missing block at dispatch. A **match** means the "
        "read installed KV in time and the linked request reused the full prefix locally "
        "on that worker. Unmatched MiB include reads without such a match.",
        "",
        "A match is **new** if the control lacked a full local prefix for the same demand ID. "
        "Cross-client matches used blocks from another client. For moves to a shorter queue, "
        "the source held a full copy and had more waiting requests than the target. "
        "These groups can overlap.",
        "",
        "| MiB | Policy | Reserved | Need | Available | Started | Installed | Matched | New | "
        "Cross-client | Shorter queue | Unmatched MiB |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mib, variant in plan.cases():
        rows = groups[mib, variant.name]
        if [r["seed"] for r in rows] != list(plan.seeds):
            raise ValueError(f"incomplete pairing for {variant.name} at {mib} MiB")
        label = f"| {mib or 'local'} | {variant.name} |"
        avg = {
            k: mean(r[k] for r in rows)
            for k in (
                "p50_us",
                "p95_us",
                "p99_us",
                "uncached_prompt_tokens",
                "computed_prompt_tokens",
                "read_bytes",
                "store_bytes",
                "requests_per_s",
                "on_time_per_s",
            )
        }
        performance.append(
            f"{label} {avg['p50_us'] / 1000:.3f} | {avg['p95_us'] / 1000:.3f} | "
            f"{avg['p99_us'] / 1000:.3f} | {avg['uncached_prompt_tokens']:,.1f} | "
            f"{avg['computed_prompt_tokens']:,.1f} | {avg['read_bytes'] / MIB:,.1f} | "
            f"{avg['store_bytes'] / MIB:,.1f} | {avg['requests_per_s']:.2f} | "
            f"{avg['on_time_per_s']:.2f} |"
        )
        if variant.control:
            changes = [r["hint_delta_p95_us"] / 1000 for r in rows]
            spread = f"{min(changes):+.3f} to {max(changes):+.3f}" if len(rows) > 1 else "—"
            paired.append(
                f"{label} {variant.control} | {mean(changes):+.3f} | {spread} | "
                f"{sum(d < 0 for d in changes)}/{len(rows)} | "
                f"{mean(r['hint_delta_local_tokens'] for r in rows):+,.1f} |"
            )
        if variant.preparation in ("transfer", "adaptive"):
            counts = [
                sum(r[k] for r in rows)
                for k in (
                    "admitted",
                    "needs_blocks",
                    "all_available",
                    "dispatched",
                    "preparations_completed",
                    "local_matches",
                    "new_local_matches",
                    "cross_client_matches",
                    "longer_queue_matches",
                )
            ]
            unmatched = sum(r["unmatched_read_bytes"] for r in rows) / MIB
            direct.append(label + "".join(f" {n:,} |" for n in counts) + f" {unmatched:,.1f} |")
    clients = min(CLIENTS, plan.requests)
    return "\n".join(
        [
            "# Shared KV capacity study · BLIS simulation",
            "",
            f"{len(records)} cold replays · {plan.requests:,} demand "
            f"request{'s' if plan.requests != 1 else ''} per replay · "
            f"{clients} client{'s' if clients != 1 else ''} · {WORKERS} workers · "
            f"{LEAD_MS} ms notice · seed{'s' if len(plan.seeds) > 1 else ''} "
            f"{', '.join(map(str, plan.seeds))}.",
            "",
            "[Study plan](plan.json) · [Per-run data](results.csv)",
            "",
            "A uses local KV. B adds shared storage. Both use load balancing unless marked "
            "+routing. C and B+hints add one-token warm-ups to A and B. D1, D2 and D3 use "
            "shared storage and cache-aware routing with warm-ups, direct reads and adaptive "
            "reads respectively. TTFT measures time to first token from demand submission.",
            "",
            "![Paired changes in p95 TTFT](paired.svg)",
            "",
            *paired,
            "",
            *direct,
            "",
            *performance,
            "",
            "## Individual reports",
            "",
            *[f"- [{r['run']}]({r['run']}/report.md)" for r in records],
            "",
        ]
    )


def summarize(root: Path) -> str:
    plan = Plan.load(root)
    records = collect(root, plan)
    groups = defaultdict(list)
    for r in records:
        groups[r["shared_mib"], r["variant"]].append(r)
    text = _render(plan, groups, records)
    plot = paired_plot(
        [
            (
                f"{mib} MiB",
                *[
                    [r["hint_delta_p95_us"] / 1000 for r in groups[mib, name]]
                    for name in ("D2", "D3")
                ],
            )
            for mib in sorted(plan.capacities_mib)
        ],
        "ms",
    )
    with (root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (root / "paired.svg").write_text(plot, encoding="utf-8")
    (root / "report.md").write_text(text, encoding="utf-8")
    return text
