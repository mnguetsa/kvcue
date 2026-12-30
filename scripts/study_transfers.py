"""Paired demand, synthetic warm-up and dedicated transfer replays on one BLIS build."""

import argparse
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.contracts import Trace
from kvcue.experiments.reporting import Report
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate_clients, load_trace
from kvcue.report import load_report

MODES = ("off", "warmup", "transfer", "adaptive")
FIXTURES = ("multi-client", "busy-worker", "hot-prefix", "competing-reads")


def replay(path: Path, trace: Trace, mode: str, explain: bool, lead: int) -> Report:
    backend = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_TRANSFER", ".tools/blis-transfer")),
        Path("configs/blis"),
        2,
        SharedConfig(),
        prefetch=mode != "off",
        routing=Routing("cache-aware", explain=explain),
        preparation=mode if mode != "off" else "warmup",
        expected_lead_ms=lead,
    )
    run(trace, backend, path)
    report = load_report(path)
    if report.trace != trace or report.metrics["completed"] != len(trace.requests):
        raise ValueError(f"{path} changed the trace or lost demand")
    return report


def comparison(root: Path, name: str, trace: Trace, controlled: bool, lead: int = 100):
    lines = [
        f"### {name}",
        "",
        "| Preparation | p95 ms | Δ ms | p99 ms | Δ local tokens | Δ uncached tokens | "
        "Speculative prompt tokens | Reads MiB | Speculative MiB | Unmatched MiB | "
        "Local matches | Other worker |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    details = []
    differences = {}
    for mode in MODES:
        folder = f"{name}/{mode}"
        report = replay(root / folder, trace, mode, controlled, lead)
        m, p = report.metrics, report.prefetch
        if mode == "off":
            reference = m
        elif mode != "warmup":
            for f in ("raw/trace.csv", "raw/routed.yaml", "raw/picker.yaml"):
                if (root / name / "off" / f).read_bytes() != (root / folder / f).read_bytes():
                    raise ValueError(f"{folder} changed the demand inputs or router")
        diff = m["ttft_us"]["p95"] - reference["ttft_us"]["p95"]
        differences[mode] = diff
        local = m["reused_local_tokens"] - reference["reused_local_tokens"]
        uncached = m["uncached_prompt_tokens"] - reference["uncached_prompt_tokens"]
        o = p.get("outcomes", {})
        lines.append(
            f"| [{mode}]({folder}/report.md) | {m['ttft_us']['p95'] / 1000:.3f} | "
            f"{diff / 1000:+.3f} | "
            f"{m['ttft_us']['p99'] / 1000:.3f} | {local:+,} | {uncached:+,} | "
            f"{p.get('computed_prompt_tokens', 0):,} | {report.shared['read_bytes'] / MIB:.2f} | "
            f"{p.get('read_bytes', 0) / MIB:.2f} | {p.get('unmatched_read_bytes', 0) / MIB:.2f} | "
            f"{o.get('local_match', 0)} | {o.get('other_worker', 0)} |"
        )
        if controlled:
            waits = ", ".join(
                f"#{h.request_id} {report.rows[h.request_id].ttft_us / 1000:.3f} ms"
                for h in trace.hints
                if h.request_id is not None
            )
            details.append(f"- {mode} · {waits}")
        if p.get("decisions"):
            d = ", ".join(f"{key} {n}" for key, n in sorted(p["decisions"].items()))
            details.append(f"- [{mode} decisions]({folder}/raw/hints.jsonl) · {d}")
    return "\n".join([*lines, "", *details, ""]), differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/transfer-study"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--lead-ms", type=int, nargs="+", default=[100])
    args = parser.parse_args()
    if any(v < 0 for v in args.lead_ms) or any(not 0 <= v < 2**63 for v in args.seeds):
        parser.error("invalid lead time or seed")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.lead_ms)) != len(args.lead_ms):
        parser.error("pass each seed and lead time once")
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "report.md").open("w", encoding="utf-8") as out:

            def write(section):
                print(section, flush=True)
                print(section, file=out, flush=True)

            write(
                "# KVCue preparation study · simulated inference\n\n"
                "All runs use cache-aware routing and shared storage. Changes compare each "
                "run with hints off on the same demand. TTFT and uncached tokens cover demand. "
                "Reads include speculative work. Unmatched MiB count speculative reads without "
                "a local match on the linked request. A match can include pre-existing KV.\n\n"
                "## Controlled follow-ups\n"
            )
            for name in FIXTURES:
                trace = load_trace(Path("configs/traces") / f"{name}.json")
                write(comparison(args.out, name, trace, True)[0])
            deltas = {}
            for lead in args.lead_ms:
                write(f"## Eight clients · 1,000 requests · {lead} ms notice\n")
                values = defaultdict(list)
                for seed in args.seeds:
                    trace = generate_clients(seed, 1000, 8, lead)
                    report, changes = comparison(
                        args.out, f"seed-{seed}-{lead}ms", trace, False, lead
                    )
                    write(report)
                    for key, v in changes.items():
                        values[key].append(v)
                deltas[lead] = dict(values)
                write("### Paired p95 changes versus hints off\n")
                for mode in MODES[1:]:
                    v = values[mode]
                    text = f"{min(v) / 1000:+.3f} ms"
                    if len(v) > 1:
                        text += f" to {max(v) / 1000:+.3f} ms across {len(v)} seeds"
                    write(f"- {mode} · {text}")
                write("")
            (args.out / "paired.json").write_text(
                json.dumps(dict(seeds=args.seeds, delta_p95_us_by_lead_ms=deltas), indent=2) + "\n"
            )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
