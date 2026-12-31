"""Isolate voluntary preparation after eviction in a one-worker BLIS replay."""

import argparse
import json
import os
import shutil
from pathlib import Path

from kvcue.adapters.blis import BlisBackend
from kvcue.contracts import Hint, Request, Trace
from kvcue.experiments.runner import run
from kvcue.gateway.signals import Limits
from kvcue.report import load_report

HISTORY = 7680
SECOND = 1_000_000
SEND = 20 * SECOND
TTL = 11 * SECOND


def study(out: Path) -> str:
    config = out / "config"
    config.mkdir(parents=True, exist_ok=False)
    base = Path("configs/blis")
    shutil.copyfile(base / "load-only.yaml", config / "load-only.yaml")
    scenario = (base / "scenario.yaml").read_text()
    for old, new in (
        ("gpus_per_node: 8", "gpus_per_node: 4"),
        ("max_model_len: 1024", "max_model_len: 8192"),
        ("kv_cache_memory_bytes: 134217728", "kv_cache_memory_bytes: 536870912"),
    ):
        if scenario.count(old) != 1:
            raise ValueError(f"Check the baseline scenario for {old}")
        scenario = scenario.replace(old, new)
    (config / "scenario.yaml").write_text(scenario)
    lines = [
        "# BLIS long-history follow-up",
        "",
        "One synthetic 7,680-token history on one Llama 3.1 70B worker (4 modeled H200s). "
        "We check a repeat hit, issue two unrelated long or short prompts, then leave "
        "the worker idle. A hint can trigger one token of generation. The final prompt "
        "adds 16 tokens at 20 s in every replay. Each TTFT is for that single follow-up.",
        "",
        "| History | Lead | TTFT ms | Local tokens | Warm ready after hint ms | "
        "Warm + final uncached prompt tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for state, size in (("evicted", HISTORY), ("resident", 16)):
        requests = (
            Request(0, 0, HISTORY, 16, 1),
            Request(2 * SECOND, 0, HISTORY, 16, 1),
            Request(4 * SECOND, 1, size, 16, 1, "other"),
            Request(6 * SECOND, 2, size, 16, 1, "other"),
            Request(SEND, 0, HISTORY, 16, 4),
        )
        expected = 0 if state == "evicted" else HISTORY
        for lead in (0, 1, 3, 10):
            folder = out / state / (f"{lead}s" if lead else "off")
            hints = (Hint("typing", SEND - lead * SECOND, 0, TTL, request_id=4),) if lead else ()
            trace = Trace(67, requests, hints)
            backend = BlisBackend(
                Path(os.getenv("KVCUE_BLIS", ".tools/blis")),
                config,
                1,
                prefetch=bool(lead),
                limits=Limits(prefix_tokens=HISTORY, max_ttl_us=TTL),
            )
            run(trace, backend, folder)
            report = load_report(folder)
            final = report.rows[-1]
            if (
                report.trace != trace
                or report.metrics["completed"] != len(requests)
                or report.metrics["reused_external_tokens"]
                or [r.local_tokens for r in report.rows[:-1]] != [0, HISTORY, 0, 0]
                or any(r.arrival_us + r.e2e_us >= SEND - 10 * SECOND for r in report.rows[:-1])
                or final.local_tokens != (HISTORY if lead else expected)
            ):
                raise ValueError(f"Invalid demand or cache state in {folder}")
            ready = "–"
            if lead:
                event = json.loads((folder / "raw/hints.jsonl").read_text())
                if (
                    event["local_tokens"] != expected
                    or event["target_outstanding"]
                    or event["outcome"] != "local_match"
                ):
                    raise ValueError(f"Invalid warm-up evidence in {folder}")
                ready = f"{(event['ready_us'] - event['arrival_us']) / 1000:.3f}"
            work = final.prompt_tokens - final.local_tokens
            work += report.prefetch.get("computed_prompt_tokens", 0)
            lines.append(
                f"| {state} | [{folder.name}]({state}/{folder.name}/report.md) | "
                f"{final.ttft_us / 1000:.3f} | {final.local_tokens} | {ready} | {work} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/history-local"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = study(args.out)
    (args.out / "report.md").write_text(report)
    print(report, end="")
