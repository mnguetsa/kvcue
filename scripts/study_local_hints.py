"""Compare local cache-aware routing with and without client warm-ups in BLIS."""

import argparse
import os
import subprocess
from pathlib import Path
from statistics import mean

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import Routing
from kvcue.contracts import Trace
from kvcue.experiments.reporting import Report
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate_clients, load_trace
from kvcue.report import load_report


def replay(path: Path, trace: Trace, hints: bool) -> Report:
    backend = BlisBackend(
        Path(os.getenv("KVCUE_BLIS", ".tools/blis")),
        Path("configs/blis"),
        2,
        prefetch=hints,
        routing=Routing("cache-aware"),
    )
    run(trace, backend, path)
    report = load_report(path)
    if report.trace != trace or report.metrics["completed"] != len(trace.requests):
        raise ValueError(f"{path} changed the trace or lost demand")
    if (
        report.shared
        or report.metrics["reused_external_tokens"]
        or report.prefetch.get("external_tokens", 0)
    ):
        raise ValueError(f"{path} used external KV")
    return report


def study(out: Path, seeds: list[int]) -> str:
    lines = [
        "# Simulated local KV with cache-aware routing",
        "",
        "Two BLIS workers replay identical demand with hints off and on. Hints trigger "
        "synthetic one-token generations using only worker-local KV. Warm tokens count "
        "prompt tokens computed by completed warm-ups. A match means full local prefix "
        "reuse after a warm-up and can also occur when routing already found the prefix.",
        "",
        "All TTFT values are in ms. Percentiles cover all demand. Fixture follow-ups "
        "are listed by request ID.",
        "",
        "| Trace | Hints | p95 | p99 | Warm tokens | Local matches | Follow-up TTFT |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]

    def pair(name: str, trace: Trace, *, fixture: bool = False) -> list[dict]:
        tails = []
        for arm in ("off", "on"):
            folder = f"{name}/{arm}"
            report = replay(out / folder, trace, hints=arm == "on")
            ttft = report.metrics["ttft_us"]
            tails.append(ttft)
            warm = report.prefetch.get("computed_prompt_tokens", 0)
            matches = report.prefetch.get("outcomes", {}).get("local_match", 0)
            followups = "–"
            if fixture:
                followups = ", ".join(
                    f"#{h.request_id} {report.rows[h.request_id].ttft_us / 1000:.3f}"
                    for h in trace.hints
                )
            lines.append(
                f"| {name} | [{arm}]({folder}/report.md) | {ttft['p95'] / 1000:.3f} "
                f"| {ttft['p99'] / 1000:.3f} | {warm} | {matches} | {followups} |"
            )
        return tails

    for name in ("multi-client", "busy-worker"):
        pair(name, load_trace(Path("configs/traces") / f"{name}.json"), fixture=True)

    means = [
        "",
        "## Eight clients · 1,000 requests per replay",
        "",
        "Each mean averages per-seed TTFT percentiles. Change is hints on minus off.",
        "",
        "| Lead | Percentile | Mean off (ms) | Mean on (ms) | Change (ms) |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for lead in (100, 200):
        pairs = [
            pair(f"seed-{seed}-{lead}ms", generate_clients(seed, 1000, 8, lead)) for seed in seeds
        ]
        for percentile in ("p95", "p99"):
            off, on = (mean(r[percentile] for r in arm) / 1000 for arm in zip(*pairs, strict=True))
            means.append(f"| {lead} ms | {percentile} | {off:.3f} | {on:.3f} | {on - off:+.3f} |")
    return "\n".join([*lines, *means, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/local-hints"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        report = study(args.out, args.seeds)
        (args.out / "report.md").write_text(report, encoding="utf-8")
        print(report, end="")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
