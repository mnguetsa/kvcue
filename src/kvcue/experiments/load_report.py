"""Verify local BLIS pressure placements and summarize matched foreground demand."""

import json
from pathlib import Path
from statistics import mean

from kvcue.adapters.blis_routing import POLICIES as WEIGHTS
from kvcue.contracts import Trace
from kvcue.experiments.load_chart import chart
from kvcue.experiments.local_load import PRESSURE, SHAPES, conditions, workload
from kvcue.experiments.metrics import percentile_rank
from kvcue.experiments.paired import TTFT_TARGET_MS
from kvcue.report import load_report


def percentile(values, p=95):
    ordered = sorted(values)
    return ordered[percentile_rank(p, len(ordered)) - 1] / 1000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(path: Path, trace: Trace, policy: str, hints: bool):
    report = load_report(path)
    config = report.summary["backend"]
    signals = report.prefetch
    if (
        report.trace != trace
        or report.metrics["completed"] != len(trace.requests)
        or report.shared
        or report.metrics["reused_external_tokens"]
        or signals.get("external_tokens")
        or signals.get("read_bytes")
        or bool(signals) != hints
        or signals.get("signals", 0) != (len(trace.hints) if hints else 0)
        or config["workers"] != 2
        or report.routing["name"] != policy
        or report.routing["weights"] != WEIGHTS[policy]
        or report.routing["affinity_clients"] != list(PRESSURE)
    ):
        raise ValueError(f"{path} inconsistent traffic, storage or routing")
    raw = read(path / "raw/result.json")
    engine = raw["reports"]["engine"]
    primers = report.rows[:2]
    targets = {client: row.worker for client, row in zip(PRESSURE, primers, strict=True)}
    if len(set(targets.values())) != 2 or set(targets.values()) != set(engine["instances"]):
        raise ValueError(f"{path} invalid background primers")
    busy = [
        100 * engine["instances"][worker]["measured_window"]["busy_share"]
        for worker in targets.values()
    ]
    if not all(0 <= value <= 100 for value in busy):
        raise ValueError(f"{path} invalid busy share")

    foreground, pressure = [], []
    for req, row in zip(trace.requests[2:], report.rows[2:], strict=True):
        if req.client_id in PRESSURE:
            if row.worker != targets[req.client_id] or row.local_tokens:
                raise ValueError(f"{path} invalid background placement or unexpected reuse")
            pressure.append(row)
        else:
            foreground.append(row)
    if any(row.scheduling_delay_us is None for row in foreground + pressure):
        raise ValueError(f"{path} missing scheduling delay")
    native = {r["id"]: r for r in raw["request_rows"]}
    if len(native) != len(raw["request_rows"]) or len(native) != (
        len(trace.requests) + signals.get("dispatched", 0)
    ):
        raise ValueError(f"{path} inconsistent warm-up count")
    for row in report.rows:
        original = native[f"request_{row.request_id}"]
        if (
            original["instance"] != row.worker
            or original["ttft_us"] != row.ttft_us
            or original["arrival_us"] != row.arrival_us
        ):
            raise ValueError(f"{path} timing or worker differs from BLIS")
    times = [r.ttft_us for r in foreground]
    warm = signals.get("computed_prompt_tokens", 0)
    # BLIS charges uncached prompt tokens at first scheduling, including
    # work that misses a warm-up deadline. Unscheduled jobs cost zero here.
    jobs = [native[f"request_{i}"] for i in range(len(report.rows), len(native))]
    finished = [j for j in jobs if j["fate"] == "completed"]
    if (
        len(finished) != signals.get("completed", 0)
        or sum(j.get("computed_tokens", 0) for j in finished) != warm
        or any(j["fate"] not in ("completed", "timed_out") for j in jobs)
    ):
        raise ValueError(f"{path} inconsistent warm-up results")
    expired = sum(j.get("computed_tokens", 0) for j in jobs if j["fate"] == "timed_out")
    return dict(
        busy_a=busy[0],
        busy_b=busy[1],
        busy=mean(busy),
        foreground=len(foreground),
        on_a=sum(r.worker == primers[0].worker for r in foreground),
        pressure=len(pressure),
        pressure_a=sum(r.worker == primers[0].worker for r in pressure),
        p50=percentile(times, 50),
        p95=percentile(times),
        p99=percentile(times, 99),
        held_out_p95=percentile(times[6::7]),
        schedule_p95=percentile(r.scheduling_delay_us for r in foreground),
        pressure_schedule_p95=percentile(r.scheduling_delay_us for r in pressure),
        within_slo=sum(t <= TTFT_TARGET_MS * 1000 for t in times),
        demand_prefill=sum(r.prompt_tokens - r.local_tokens for r in foreground),
        warm_prefill=warm + expired,
        timed_out_prefill=expired,
        total_prefill=report.metrics["uncached_prompt_tokens"] + warm + expired,
        full_hits=sum(
            r.local_tokens >= trace.requests[r.request_id].prefix_tokens for r in foreground
        ),
        preemptions=report.metrics["preemptions"],
        sent=signals.get("dispatched", 0),
        finished=signals.get("completed", 0),
        matches=signals.get("outcomes", {}).get("local_match", 0),
        late=signals.get("outcomes", {}).get("late", 0),
        other_worker=signals.get("outcomes", {}).get("other_worker", 0),
        all_demand_p95=report.metrics["ttft_us"]["p95"] / 1000,
    )


def compare_pair(root, trace, policy):
    off = measure(root / "off", trace, policy, False)
    on = measure(root / "on", trace, policy, True)
    for artifact in ("raw/routed.yaml", "raw/picker.yaml", "raw/version.json"):
        if (root / "off" / artifact).read_bytes() != (root / "on" / artifact).read_bytes():
            raise ValueError(f"{root} mismatch in {artifact}")
    return {"seed": trace.seed, "off": off, "on": on}


def aggregate(pairs):
    def averages(arm):
        return {key: mean(r[arm][key] for r in pairs) for key in pairs[0][arm]}

    diffs = [r["on"]["p95"] - r["off"]["p95"] for r in pairs]
    return dict(
        off=averages("off"),
        on=averages("on"),
        delta=mean(diffs),
        low=min(diffs),
        high=max(diffs),
        faster=sum(d < 0 for d in diffs),
    )


def render(rows, seeds, requests):
    lines = [
        "# Local KV load sensitivity in BLIS",
        "",
        f"Simulated two-worker replay with eight clients, {requests:,} foreground requests "
        f"per arm and seeds {', '.join(map(str, seeds))}. "
        "Background jobs and one-token warm-ups consume capacity. "
        "Only foreground requests enter the latency percentiles.",
        "",
        "Each time is a mean of per-seed percentiles in ms. Δ is hints on minus off. "
        "The range spans paired seed changes. A negative change favors hints. "
        "Busy percentages measure engine step time. A and B are identified by their primers.",
        "",
    ]
    for policy in dict.fromkeys(row["policy"] for row in rows):
        lines += [
            f"## {policy}",
            "",
            "| Pressure | Mean gap setting (ms) | Off A/B busy % | On A/B busy % | "
            "p95 off | p95 on | Δ p95 | Range | Seeds faster | p99 off/on |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in rows:
            if row["policy"] != policy:
                continue
            r = row["means"]
            off, on = r["off"], r["on"]
            gap = str(row["gap_ms"]) + (" burst" if row["burst"] else "")
            lines.append(
                f"| {row['shape']} | {gap} | {off['busy_a']:.1f}/{off['busy_b']:.1f} | "
                f"{on['busy_a']:.1f}/{on['busy_b']:.1f} | {off['p95']:.3f} | {on['p95']:.3f} | "
                f"{r['delta']:+.3f} | {r['low']:+.3f} to {r['high']:+.3f} | "
                f"{r['faster']}/{len(seeds)} | {off['p99']:.2f}/{on['p99']:.2f} |"
            )
        lines.append("")
    lines += [
        "## Additional checks",
        "",
        "Every seventh foreground turn has no hint in either arm. Prefill counts include "
        "demand and all warm-ups charged by BLIS, including timed-out work. "
        "Pressure delay is time until first scheduling, including normal batching.",
        "",
        "| Router | Pressure | Gap (ms) | Δ unhinted p95 | Δ prefill tokens | "
        "Pressure delay p95 off/on | Warm-ups sent | Unfinished | Local matches |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        off, on = (row["means"][arm] for arm in ("off", "on"))
        gap = str(row["gap_ms"]) + (" burst" if row["burst"] else "")
        lines.append(
            f"| {row['policy']} | {row['shape']} | {gap} | "
            f"{on['held_out_p95'] - off['held_out_p95']:+.2f} | "
            f"{on['total_prefill'] - off['total_prefill']:+.1f} | "
            f"{off['pressure_schedule_p95']:.1f}/{on['pressure_schedule_p95']:.1f} | "
            f"{on['sent']:.1f} | {on['sent'] - on['finished']:.1f} | {on['matches']:.1f} |"
        )
    lines += [
        "",
        "Counts are means per replay. See summary.json for individual seeds and study.json "
        "for the configuration. This study uses the simulated llm-d router and local GPU KV. "
        "It contains no LMCache, Dynamo or physical GPU measurements.",
        "",
    ]
    return "\n".join(lines)


def summarize(root: Path):
    spec = read(root / "study.json")
    seeds, count = spec["seeds"], spec["requests"]
    if (
        spec["study"] != "local-load"
        or spec["schema"] != 1
        or not seeds
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("invalid load study")
    rows = []
    policies, levels = conditions(spec.get("replicate", False))
    for policy in policies:
        for shape in SHAPES:
            for gap, burst in levels:
                folder = root / policy / shape / ("burst" if burst else str(gap))
                pairs = [
                    compare_pair(
                        folder / str(seed), workload(seed, count, 1000 * gap, shape, burst), policy
                    )
                    for seed in seeds
                ]
                rows.append(
                    dict(
                        policy=policy,
                        shape=shape,
                        gap_ms=gap,
                        burst=burst,
                        means=aggregate(pairs),
                        pairs=pairs,
                    )
                )
    text = render(rows, seeds, count)
    (root / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (root / "report.md").write_text(text, encoding="utf-8")
    (root / "report.html").write_text(chart(rows), encoding="utf-8")
    return text
