"""Replay matched TTFT controls and join the default A/B rows to simulated reads."""

import argparse
import csv
import json
import os
import subprocess
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_storage import SharedConfig
from kvcue.contracts import Trace
from kvcue.experiments.reporting import Report
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate
from kvcue.report import load_report


def controls(trace: Trace):
    config = Path("configs/blis")
    local = BlisBackend(Path(os.getenv("KVCUE_BLIS", ".tools/blis")), config, 2)
    shared = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")), config, 2, SharedConfig()
    )
    yield "local", trace, local
    yield "shared", trace, shared
    yield "offline", trace, replace(shared, shared=SharedConfig(fault="offline"))
    yield (
        "fast-read",
        trace,
        replace(shared, registry_overlay=Path("configs/diagnostics/fast-read")),
    )
    for factor in (2, 4, 10):
        requests = tuple(replace(r, arrival_us=r.arrival_us * factor) for r in trace.requests)
        spaced = replace(trace, requests=requests)
        yield f"spacing-{factor}x-local", spaced, local
        yield f"spacing-{factor}x-shared", spaced, shared
    short = replace(trace, requests=tuple(replace(r, output_tokens=1) for r in trace.requests))
    yield "one-token-local", short, local
    yield "one-token-shared", short, shared


def match_requests(directory: Path, local: Report, shared: Report) -> str:
    """Keep offsets from arrival so overlapping reads cannot be double-counted."""
    if local.trace != shared.trace:
        raise ValueError("the local and shared traces differ")
    raw = directory / "shared" / "raw"
    reads = defaultdict(list)
    with (raw / "storage.jsonl").open(encoding="utf-8") as events:
        for line in events:
            job = json.loads(line)
            if job["op"] == "read":
                reads[job["request"]].append(job)
    native = json.loads((raw / "result.json").read_text(encoding="utf-8"))
    disk = {
        r["id"]: r.get("cached_tokens_by_source", {}).get("disk", 0) for r in native["request_rows"]
    }
    ranked = sorted(shared.rows, key=lambda row: row.ttft_us, reverse=True)
    with (directory / "requests.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "id,a_worker,b_worker,a_ttft_us,b_ttft_us,a_schedule_us,b_schedule_us,"
            "a_local_tokens,b_local_tokens,b_disk_tokens,read_jobs,"
            "first_submit_us,last_finish_us".split(",")
        )
        for b in ranked:
            a = local.rows[b.request_id]  # load_report validates ID order and arrival times.
            key = f"request_{b.request_id}"
            jobs = reads.get(key, [])
            first = min((j["submitted_us"] - b.arrival_us for j in jobs), default=None)
            last = max((j["now_us"] - b.arrival_us for j in jobs), default=None)
            writer.writerow(
                [
                    b.request_id,
                    a.worker,
                    b.worker,
                    a.ttft_us,
                    b.ttft_us,
                    a.scheduling_delay_us,
                    b.scheduling_delay_us,
                    a.local_tokens,
                    b.local_tokens,
                    disk[key],
                    len(jobs),
                    first,
                    last,
                ]
            )
    hits = sum(disk[f"request_{r.request_id}"] > 0 for r in ranked[:50])
    moved = sum(a.worker != b.worker for a, b in zip(local.rows, shared.rows, strict=True))
    return (
        f"{hits} of the 50 slowest shared requests reused disk tokens. "
        f"{moved} requests changed worker. [Paired requests]({directory.name}/requests.csv)"
    )


def study(directory: Path, seed: int) -> str:
    lines = [
        f"## Seed {seed}",
        "",
        "| Run | p95 TTFT | Mean TTFT | Mean to first schedule | Mean after | Disk tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, trace, backend in controls(generate(seed, 1000)):
        path = directory / name
        run(trace, backend, path)
        report = load_report(path)
        if any(
            r.status != "completed"
            or r.scheduling_delay_us is None
            or not 0 <= r.scheduling_delay_us <= r.ttft_us
            for r in report.rows
        ):
            raise ValueError(f"{path} requires complete scheduling and TTFT measurements")
        before = mean(r.scheduling_delay_us for r in report.rows)
        total = mean(r.ttft_us for r in report.rows)
        p95 = report.metrics["ttft_us"]["p95"]
        lines.append(
            f"| [{name}]({seed}/{name}/report.md) | {p95 / 1000:.3f} | {total / 1000:.3f} "
            f"| {before / 1000:.3f} | {(total - before) / 1000:.3f} | "
            f"{report.shared.get('disk_tokens', 0):,} |"
        )
    paired = match_requests(
        directory, load_report(directory / "local"), load_report(directory / "shared")
    )
    return "\n".join([*lines, "", paired, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/ttft-study"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "report.md").open("w", encoding="utf-8") as output:
            print("# Simulated TTFT in milliseconds · 1,000 requests per run\n", file=output)
            for seed in args.seeds:
                table = study(args.out / str(seed), seed)
                print(table, flush=True)
                print(table, file=output, flush=True)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
