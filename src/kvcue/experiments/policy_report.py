"""Report latency, speculative bandwidth, duplicate writes and retrieval trade-offs."""

import csv
import json
from pathlib import Path
from statistics import mean

from kvcue.adapters.blis_policy import POLICY_VERSION
from kvcue.adapters.blis_storage import MIB
from kvcue.experiments.paired import paired_plot
from kvcue.experiments.policy_audit import collect
from kvcue.experiments.policy_study import PolicyPlan


def _table(headers: str, rows: list[list[str]]) -> list[str]:
    cols = headers.split("|")
    if any(len(row) != len(cols) for row in rows):
        raise ValueError("inconsistent table width")
    return [
        "| " + " | ".join(cols) + " |",
        "| --- |" + " ---: |" * (len(cols) - 1),
        *["| " + " | ".join(row) + " |" for row in rows],
        "",
    ]


def render(plan: PolicyPlan, records: list[dict]) -> tuple[str, str]:
    groups = {a.name: [r for r in records if r["arm"] == a.name] for a in plan.arms()}
    for name, rows in groups.items():
        if [r["seed"] for r in rows] != list(plan.seeds):
            raise ValueError(f"{name} missing paired seeds")

    def avg(name, key):
        return mean(r[key] for r in groups[name])

    def ms(name, key):
        return f"{avg(name, key) / 1000:,.3f}"

    def volume(name, key):
        return f"{avg(name, key) / MIB:,.1f}"

    def delta(name, control, key):
        return [
            (r[key] - b[key]) / 1000 for r, b in zip(groups[name], groups[control], strict=True)
        ]

    def paired(name, control, key):
        changes = delta(name, control, key)
        return f"{mean(changes):+.3f} ({sum(v < 0 for v in changes)}/{len(changes)})"

    lines = [
        "# KVCue · Shared I/O policies",
        "",
        f"{len(records)} cold BLIS replays · {plan.requests} requests each · "
        f"{plan.tokens:,} tokens · {plan.spacing}× spacing · {plan.profile} · "
        f"{plan.shared_mib:,} MiB on {plan.device}",
        "",
        f"Seeds {', '.join(map(str, plan.seeds))}. "
        "[Plan](plan.json) · [Data by seed](results.csv) · "
        f"[Idle calibration](calibration/{plan.tokens}/report.md)",
        "",
        "All arms use the same cache-aware router. TTFT starts at final submission. "
        "Tables average per-replay values across seeds. Negative changes mean faster TTFT. "
        "Counts in parentheses show how many seeds improved. A tie counts as no improvement.",
        "",
        "Local has no shared storage. Shared has no advance reads. Client and Server "
        "use distinct signals with the same direct read admission rule. The raw- prefix "
        "disables write filtering. The -open suffix removes the speculative rate cap.",
        "",
        "## 1. Check for duplicate blocks before writing",
        "",
        "Compare each policy with its raw- counterpart. Duplicate MiB counts accepted "
        "blocks that added no new KV at completion. Skipped MiB counts avoided submissions "
        "within the filtered replay. Subsequent placements can change between replays.",
        "",
    ]
    writes = []
    for arm in groups:
        raw = "raw-" + arm
        if raw in groups:
            writes.append(
                [
                    arm,
                    volume(raw, "store_bytes"),
                    volume(arm, "store_bytes"),
                    volume(raw, "duplicate_bytes"),
                    volume(arm, "duplicate_bytes"),
                    volume(arm, "skipped_bytes"),
                    paired(arm, raw, "p95_us"),
                ]
            )
    lines += _table(
        "Policy|Raw write MiB|Filtered MiB|Raw duplicate MiB|"
        "Remaining duplicate MiB|Skipped MiB|Δ p95 ms",
        writes,
    )
    if not plan.demand_only:
        lines += [
            "## 2. Compare predictors at equal limits",
            "",
            f"One shared bucket allows {plan.rate_mib_s:,} MiB/s with a {plan.burst_mib:,} MiB "
            "burst. An approved read pays for its full payload at dispatch, even if it expires. "
            "The cap covers speculative reads only. Actual spending can differ.",
            "",
        ]
        signals = []
        for name in ("raw-client", "raw-server", "client", "server", "client-open", "server-open"):
            signals.append(
                [
                    name,
                    volume(name, "speculative_bytes"),
                    volume(name, "demand_read_bytes"),
                    f"{avg(name, 'bandwidth_skips'):.1f}",
                    f"{avg(name, 'local_matches'):.1f}",
                    f"{avg(name, 'cross_client_matches'):.1f}",
                    f"{avg(name, 'longer_queue_matches'):.1f}",
                ]
            )
        lines += _table(
            "Policy|Speculative MiB|Demand MiB|Budget skips|Matches|Cross-client|Shorter queue",
            signals,
        )
        comparisons = []
        for left, right in (
            ("raw-client", "raw-server"),
            ("client", "server"),
            ("client", "shared"),
            ("client", "local"),
            ("client-open", "server-open"),
            ("client-adaptive", "server-adaptive"),
        ):
            comparisons.append(
                [
                    f"{left} vs {right}",
                    *[paired(left, right, k) for k in ("mean_ttft_us", "p95_us", "p99_us")],
                ]
            )
        lines += _table("Prediction comparison|Δ mean ms|Δ p95 ms|Δ p99 ms", comparisons)
    lines += [
        "## Fetch or recompute at demand"
        if plan.demand_only
        else "## 3. Fetch or recompute at demand",
        "",
        "Adaptive compares estimated storage and staging time with calibrated prefill "
        f"({records[0]['prefill_us_per_block']} µs/block). Recompute skips new shared "
        "demand reads. Local and host hits remain available. Changes are relative to "
        "normal retrieval with identical signal and write policies.",
        "",
        "Size changes count requests whose scheduled block count differed from the "
        "estimate at the first positive lookup. A decision can span several read jobs.",
        "",
    ]
    choices = []
    charts = []
    for base in ("shared",) if plan.demand_only else ("shared", "client", "server"):
        adaptive = base + "-adaptive"
        recompute = base + "-recompute"
        alt = base + "-projected" if plan.projected else recompute
        charts.append((base, delta(adaptive, base, "p95_us"), delta(alt, base, "p95_us")))
        for arm in [base, adaptive, recompute] + ([alt] if plan.projected else []):
            choices.append(
                [
                    arm,
                    f"{avg(arm, 'fetch_decisions'):.1f}",
                    f"{avg(arm, 'recompute_decisions'):.1f}",
                    f"{avg(arm, 'size_mismatches'):.1f}",
                    f"{avg(arm, 'uncached_prompt_tokens'):,.1f}",
                    volume(arm, "demand_read_bytes"),
                    paired(arm, base, "mean_ttft_us") if arm != base else "—",
                    paired(arm, base, "p95_us") if arm != base else "—",
                ]
            )
    lines += _table(
        "Policy|Fetch|Recompute|Size changes|Uncached tokens|Demand MiB|Δ mean ms|Δ p95 ms",
        choices,
    )
    lines += [
        (
            "Auto uses flow counts. Live projects the remaining transfers and credits "
            "overlap with queued prompt work, capped at one prefix."
            if plan.projected
            else "Auto uses the time estimate. "
            "Skip declines every new demand read from shared storage."
        ),
        "",
        "![Paired p95 changes for demand decisions](paired.svg)",
        "",
        "## Latency and traffic across all policies",
        "",
        "Times are in milliseconds. No hint is mean TTFT on the same subset of requests "
        "with no linked client signal across every arm. Wait covers the first and last "
        "quarters of arrivals before their first scheduled batch. A growing wait can "
        "indicate overload. Reads include speculation.",
        "",
    ]
    summary = []
    for name, g in groups.items():
        unhinted = ms(name, "no_hint_mean_us") if all(r["no_hint_count"] for r in g) else "—"
        summary.append(
            [
                name,
                ms(name, "mean_ttft_us"),
                ms(name, "p95_us"),
                ms(name, "p99_us"),
                unhinted,
                f"{avg(name, 'early_wait_us') / 1000:.1f} → {avg(name, 'late_wait_us') / 1000:.1f}",
                volume(name, "read_bytes"),
                volume(name, "store_bytes"),
                volume(name, "rejected_bytes"),
            ]
        )
    lines += _table("Policy|Mean|p95|p99|No hint|Wait|Read MiB|Write MiB|Rejected MiB", summary)
    lines += [
        "## Individual reports",
        "",
        *[f"- [{r['run']}]({r['run']}/report.md)" for r in records],
        "",
    ]
    plot = paired_plot(
        charts,
        "ms",
        labels=("Auto", "Live" if plan.projected else "Skip"),
        heading="Demand decisions vs normal retrieval · change in p95 TTFT",
    )
    return "\n".join(lines), plot


def summarize(root: Path) -> str:
    saved = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    plan = PolicyPlan(**{**saved["plan"], "seeds": tuple(saved["plan"]["seeds"])})
    version = saved["io_version"]
    if version != POLICY_VERSION and (version != "kvcue-policy-v1" or plan.projected):
        raise ValueError("incompatible I/O policy extension")
    if any(saved.get(k) != v for k, v in plan.manifest(version).items()):
        raise ValueError("incompatible I/O study plan")
    records = collect(root, plan, version)
    report, plot = render(plan, records)
    with (root / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (root / "paired.svg").write_text(plot, encoding="utf-8")
    (root / "report.md").write_text(report, encoding="utf-8")
    return report
