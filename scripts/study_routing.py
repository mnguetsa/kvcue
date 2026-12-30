"""Compare worker selection and client hints independently on matched BLIS traces."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.contracts import Trace
from kvcue.experiments.reporting import Report
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate_clients, load_trace
from kvcue.report import load_report


def replay(path: Path, trace: Trace, policy: str, hints: bool, explain: bool) -> Report:
    backend = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")),
        Path("configs/blis"),
        2,
        SharedConfig(),
        prefetch=hints,
        routing=Routing(policy, explain=explain),
    )
    run(trace, backend, path)
    report = load_report(path)
    if report.trace != trace or report.metrics["completed"] != len(trace.requests):
        raise ValueError(f"{path} changed the trace or lost demand")
    return report


def controlled(root: Path, name: str) -> str:
    trace = load_trace(Path("configs/traces") / f"{name}.json")
    ids = [h.request_id for h in trace.hints]
    lines = [
        f"## {name}",
        "",
        "Follow-up IDs " + ", ".join(map(str, ids)) + ". Latencies in ms. "
        "Read volume includes warm-ups.",
        "",
        "| Policy | Hints | Follow-up workers | Follow-up TTFT | All-demand p95 | Reads |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for policy in ("load-only", "load-queue", "cache-aware", "locality-first"):
        for hints in (False, True):
            folder = f"{name}/{policy}" + ("-hints" if hints else "")
            report = replay(root / folder, trace, policy, hints, True)
            targets = ", ".join(report.rows[i].worker for i in ids)
            times = ", ".join(f"{report.rows[i].ttft_us / 1000:.3f}" for i in ids)
            lines.append(
                f"| [{policy}]({folder}/report.md) | {'on' if hints else 'off'} | {targets} "
                f"| {times} | {report.metrics['ttft_us']['p95'] / 1000:.3f} "
                f"| {report.shared['read_bytes'] / MIB:.2f} MiB |"
            )
    decisions = root / name / "cache-aware-hints/raw/routing.jsonl"
    lines += [
        "",
        "### Cache-aware scores with hints",
        "",
        "Higher scores win. Active and queue scores favor less work. A dash means no queue sample.",
        "",
        "| Kind | ID | Candidate | In flight | Active | Queue | Prefix | Total | Chosen |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for line in decisions.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["kind"] == "demand" and event["request_id"] not in ids:
            continue
        for worker, scores in event["candidates"].items():
            lines.append(
                f"| {event['kind']} | {event['request_id']} | {worker} | {scores['in_flight']} "
                f"| {scores['active']:.3f} | {scores.get('queue', '–')} | {scores['prefix']:.3f} "
                f"| {scores['score']:.3f} | {'yes' if worker == event['worker'] else ''} |"
            )
    return "\n".join([*lines, ""])


def sustained(root: Path, seeds: list[int], lead: int) -> str:
    lines = [
        f"## Eight clients · {lead} ms notice",
        "",
        "Each row covers 1,000 completed demand requests. Change is p95 TTFT versus "
        "load-only with the same seed and hint setting. Matches count completed warm-ups "
        "followed by full local reuse. Reads include speculative work.",
        "",
        "| Seed | Hints | Policy | p95 ms | Change ms | p99 ms | Local tokens | "
        "Reads MiB | Matches | Other worker |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    changes = {
        "Routing alone vs B": [],
        "Adding hints to cache-aware routing": [],
        "Combined policy D vs B": [],
    }
    for seed in seeds:
        trace = generate_clients(seed, 1000, 8, lead)
        p95 = {}
        for hints in (False, True):
            for policy in ("load-only", "load-queue", "cache-aware"):
                folder = f"seed-{seed}-{lead}ms/{policy}" + ("-hints" if hints else "")
                report = replay(root / folder, trace, policy, hints, False)
                ttft = report.metrics["ttft_us"]
                p95[policy, hints] = ttft["p95"]
                reference = p95["load-only", hints]
                outcome = report.prefetch.get("outcomes", {})
                matches = outcome.get("local_match", 0) if hints else "–"
                other = outcome.get("other_worker", 0) if hints else "–"
                lines.append(
                    f"| {seed} | {'on' if hints else 'off'} | [{policy}]({folder}/report.md) "
                    f"| {ttft['p95'] / 1000:.3f} | {(ttft['p95'] - reference) / 1000:+.3f} "
                    f"| {ttft['p99'] / 1000:.3f} | {report.metrics['reused_local_tokens']:,} "
                    f"| {report.shared['read_bytes'] / MIB:.2f} | {matches} | {other} |"
                )
        b, routed, combined = (
            p95["load-only", False],
            p95["cache-aware", False],
            p95["cache-aware", True],
        )
        changes["Routing alone vs B"].append(routed - b)
        changes["Adding hints to cache-aware routing"].append(combined - routed)
        changes["Combined policy D vs B"].append(combined - b)
    lines += [
        "",
        "### Paired changes in p95 TTFT",
        "",
        "B uses load-only routing with hints off. Negative changes mean a shorter wait.",
        "",
    ]
    for label, deltas in changes.items():
        change = f"{min(deltas) / 1000:+.3f} ms"
        if len(seeds) > 1:
            change += f" to {max(deltas) / 1000:+.3f} ms across {len(seeds)} seeds"
        lines.append(f"- {label} · {change}")
    return "\n".join([*lines, ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/routing-study"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--lead-ms", nargs="+", type=int, default=[100])
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "report.md").open("w", encoding="utf-8") as output:
            print("# Routing and hints · simulated inference\n", file=output)
            for name in ("multi-client", "busy-worker", "hot-prefix"):
                table = controlled(args.out, name)
                print(table, flush=True)
                print(table, file=output, flush=True)
            for lead in args.lead_ms:
                table = sustained(args.out, args.seeds, lead)
                print(table, flush=True)
                print(table, file=output, flush=True)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
