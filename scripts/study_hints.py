"""Replay both client-signal fixtures with matched demand, routing and worker budgets."""

import argparse
import os
import subprocess
from dataclasses import replace
from pathlib import Path

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.contracts import Trace
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate_clients, load_trace
from kvcue.report import load_report


def controls(trace: Trace):
    config = Path("configs/blis")
    local = BlisBackend(Path(os.getenv("KVCUE_BLIS", ".tools/blis")), config, 2)
    shared = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")), config, 2, SharedConfig()
    )
    yield "local", trace, local
    yield "shared", trace, shared
    yield "local-hints", trace, replace(local, prefetch=True)
    hinted = replace(shared, prefetch=True)
    yield "shared-hints", trace, hinted
    for lead_ms in (50, 20, 0):
        hints = tuple(
            replace(h, arrival_us=trace.requests[h.request_id].arrival_us - 1000 * lead_ms)
            for h in trace.hints
        )
        yield f"lead-{lead_ms}ms", replace(trace, hints=hints), hinted
    cancelled = tuple(replace(h, cancel_us=h.arrival_us + 500) for h in trace.hints)
    yield "cancelled", replace(trace, hints=cancelled), hinted


def study(name: str, out: Path) -> str:
    trace = load_trace(Path("configs/traces") / f"{name}.json")
    ids = [h.request_id for h in trace.hints]
    lines = [
        f"## {name}",
        "",
        "Follow-up TTFT in ms, in request ID order " + ", ".join(map(str, ids)) + ". "
        "Read volumes cover all jobs. Extra prefill counts completed warm-ups only.",
        "",
        "| Run | Follow-up TTFT | All-demand p95 | Shared reads | Other clients | Extra tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case, workload, backend in controls(trace):
        path = out / name / case
        run(workload, backend, path)
        report = load_report(path)
        if report.trace.requests != trace.requests or report.metrics["completed"] != len(
            trace.requests
        ):
            raise ValueError(f"{path} changed or lost demand")
        times = ", ".join(f"{report.rows[i].ttft_us / 1000:.3f}" for i in ids)
        lines.append(
            f"| [{case}]({name}/{case}/report.md) | {times} | "
            f"{report.metrics['ttft_us']['p95'] / 1000:.3f} | "
            f"{report.shared.get('read_bytes', 0) / MIB:.2f} MiB | "
            f"{report.shared.get('cross_client_bytes', 0) / MIB:.2f} MiB | "
            f"{report.prefetch.get('computed_prompt_tokens', 0)} |"
        )
    return "\n".join([*lines, ""])


def sustained(out: Path, seeds: list[int]) -> str:
    config = Path("configs/blis")
    shared = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")), config, 2, SharedConfig()
    )
    lines = [
        "## Eight clients · 1,000 requests per replay",
        "",
        "Latency is p95 TTFT across all demand, in ms. The two runs in each row use "
        "identical traces. Cross-client matches require a completed warm-up with shared disk "
        "reuse, bytes from another client and a subsequent full local match.",
        "",
        "| Seed | Lead | Shared | With hints | Change | Dispatched | Local matches | "
        "Cross-client matches |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seed in seeds:
        for lead in (100, 200):
            trace = generate_clients(seed, 1000, 8, lead)
            path = out / f"clients-{seed}-{lead}ms"
            a = run(trace, shared, path / "shared")
            b = run(trace, replace(shared, prefetch=True), path / "hints")
            if min(a["metrics"]["completed"], b["metrics"]["completed"]) != 1000:
                raise ValueError(f"{path} incomplete demand")
            before, after = (r["metrics"]["ttft_us"]["p95"] / 1000 for r in (a, b))
            p = b["backend"]["prefetch"]
            lines.append(
                f"| {seed} | {lead} ms | [{before:.3f}]({path.name}/shared/report.md) "
                f"| [{after:.3f}]({path.name}/hints/report.md) | {after - before:+.3f} "
                f"| {p['dispatched']} | {p['outcomes'].get('local_match', 0)} "
                f"| {p['cross_client_matches']} |"
            )
    return "\n".join([*lines, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/hint-study"))
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="also run sustained load for these seeds"
    )
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "report.md").open("w", encoding="utf-8") as output:
            print("# Simulated client hints\n\nControlled fixtures use seed 42.\n", file=output)
            for name in ("multi-client", "busy-worker"):
                table = study(name, args.out)
                print(table, flush=True)
                print(table, file=output, flush=True)
            if args.seeds:
                table = sustained(args.out, args.seeds)
                print(table)
                print(table, file=output)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
