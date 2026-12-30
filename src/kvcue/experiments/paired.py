"""Shared per-replay measurements for paired studies on identical demand."""

import json
import platform
import subprocess
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

from kvcue.experiments.metrics import percentile_rank
from kvcue.experiments.reporting import Report

# Illustrative TTFT target for both simulation studies.
TTFT_TARGET_MS = 150


def environment() -> dict:
    try:
        revision = subprocess.check_output(
            ["git", "describe", "--always", "--dirty", "--exclude", "*"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "revision": revision,
    }


def _hint_counts(path: Path, control: Report | None, expected: int) -> tuple[int, int, int, int]:
    """Measure availability at dispatch and local matches at demand independently."""
    if control is None:
        return 0, 0, 0, 0
    needs = available = matches = gained = moved = 0
    with (path / "raw/hints.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            # Only direct policies capture a dispatch snapshot. D3 can skip
            # a read even when the shared store has every missing block.
            candidates = {c["worker"]: c for c in event.get("candidates", [])}
            if candidates:
                target = candidates[event["worker"]]
                if target["missing"]:
                    needs += 1
                    available += target["missing"] == target["available"]
            if event["outcome"] != "local_match":
                continue
            matches += 1
            i = event["demand_id"]
            gained += control.rows[i].local_tokens < control.trace.requests[i].prefix_tokens
            # The worker referenced by a hint may differ from the publisher.
            if candidates:
                source = candidates[event["source_worker"]]
                moved += source["missing"] == 0 and source["waiting"] > target["waiting"]
    if matches != expected:
        raise ValueError(f"{path} inconsistent hint outcomes")
    return needs, available, gained, moved


def measure(report: Report, path: Path, control: Report | None) -> dict:
    m, s, p = report.metrics, report.shared, report.prefetch
    outcomes = p.get("outcomes", {})
    matched = outcomes.get("local_match", 0)
    needs, available, gained, moved = _hint_counts(path, control, matched)
    if p.get("mode") in ("transfer", "adaptive") and not (
        matched <= p["completed"] <= p["dispatched"] <= available <= needs <= p["admitted"]
    ):
        raise ValueError(f"{path} inconsistent transfer counts")
    elapsed = max(r.arrival_us + r.e2e_us for r in report.rows) - report.rows[0].arrival_us
    on_time = sum(r.ttft_us <= TTFT_TARGET_MS * 1000 for r in report.rows)
    # Decompose the same slow requests. Percentiles of separate stages do not add.
    n = percentile_rank(5, len(report.rows))
    tail = sorted(report.rows, key=lambda r: r.ttft_us, reverse=True)[:n]
    return {
        "completed": m["completed"],
        "preemptions": m["preemptions"],
        **{f"{q}_us": t for q, t in m["ttft_us"].items()},
        "duration_us": elapsed,
        "requests_per_s": m["completed"] * 1_000_000 / elapsed,
        "on_time": on_time,
        "on_time_per_s": on_time * 1_000_000 / elapsed,
        "tail_requests": n,
        "tail_external_hits": sum(r.external_tokens > 0 for r in tail),
        "tail_mean_scheduling_delay_us": mean(r.scheduling_delay_us for r in tail),
        "tail_mean_after_scheduling_us": mean(r.ttft_us - r.scheduling_delay_us for r in tail),
        **{
            k: m[k]
            for k in (
                "prompt_tokens",
                "reused_local_tokens",
                "reused_external_tokens",
                "uncached_prompt_tokens",
            )
        },
        **{
            k: s.get(k, 0)
            for k in (
                "read_bytes",
                "store_bytes",
                "read_job_us",
                "cross_client_bytes",
                "cross_worker_bytes",
                "evictions",
                "peak_bytes",
                "disk_tokens",
                "host_tokens",
            )
        },
        **{
            k: p.get(k, 0)
            for k in (
                "signals",
                "admitted",
                "dispatched",
                "cross_client_matches",
                "unmatched_read_bytes",
                "computed_prompt_tokens",
            )
        },
        "speculative_bytes": p.get("read_bytes", 0),
        "preparations_completed": p.get("completed", 0),
        "needs_blocks": needs,
        "all_available": available,
        "local_matches": matched,
        "new_local_matches": gained,
        "longer_queue_matches": moved,
        "other_worker": outcomes.get("other_worker", 0),
        "hint_delta_p95_us": m["ttft_us"]["p95"] - control.metrics["ttft_us"]["p95"]
        if control
        else None,
        "hint_delta_local_tokens": m["reused_local_tokens"] - control.metrics["reused_local_tokens"]
        if control
        else None,
    }


def paired_plot(
    cases: list[tuple[str, list[float], list[float]]],
    unit: str,
    *,
    labels: tuple[str, str] = ("D2", "D3"),
    heading: str = "Effect of advance reads on p95 TTFT",
) -> str:
    """Plot two series of paired changes against a common control in each row."""
    series = []
    for label, first, second in cases:
        series.append((label, escape(labels[0]), "#006e74", first))
        series.append((label, escape(labels[1]), "#944218", second))
    bound = max(1, max(abs(value) for *_, values in series for value in values))

    def x(ms):
        return 455 + 250 * ms / bound

    bottom = 106 + 76 * len(cases)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="840" height="{bottom + 44}" '
        f'viewBox="0 0 840 {bottom + 44}" '
        'font-family="system-ui,sans-serif" fill="#192d43" font-size="14">',
        f"<title>{escape(heading)} ({escape(unit)})</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="20" y="29" font-size="19" font-weight="bold">'
        f"{escape(heading)} ({escape(unit)})</text>",
        '<text x="20" y="54">Dots show paired seeds. Diamonds show the mean. '
        "Each comparison uses the same storage budget.</text>",
        '<text x="205" y="85" fill="#006e74">← Faster</text>',
        '<text x="705" y="85" text-anchor="end">Slower →</text>',
        '<text x="811" y="85" text-anchor="end">Mean Δ</text>',
    ]
    for tick in (-bound, -bound / 2, 0, bound / 2, bound):
        stroke = "#718096" if tick == 0 else "#dee5ec"
        svg.append(
            f'<path d="M{x(tick)} 98V{bottom}" stroke="{stroke}"/>'
            f'<text x="{x(tick)}" y="{bottom + 24}" text-anchor="middle">{tick:.3g}</text>'
        )
    for i, (label, name, color, values) in enumerate(series):
        y = 119 + (i // 2) * 76 + i % 2 * 29
        if not i % 2:
            svg.append(f'<text x="20" y="{y + 19}">{escape(label)}</text>')
        svg.append(f'<g fill="{color}"><text x="163" y="{y + 5}">{name}</text>')
        for ms in values:
            svg.append(f'<circle cx="{x(ms):.2f}" cy="{y}" r="5" fill-opacity=".52"/>')
        avg = mean(values)
        svg.append(
            f'<path d="M{x(avg):.2f} {y - 8}l7 8-7 8-7-8z" stroke="white"/>'
            f'<text x="811" y="{y + 5}" text-anchor="end">{avg:+.3f}</text></g>'
        )
    return "\n".join([*svg, "</svg>", ""])
