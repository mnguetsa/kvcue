"""One replay protocol for all backends."""

import json
from dataclasses import asdict
from pathlib import Path

from kvcue.contracts import Backend, Result, Trace
from kvcue.experiments.metrics import summarize
from kvcue.experiments.reporting import Report
from kvcue.experiments.workload import save_trace


def validate(trace: Trace, rows: list[Result]) -> None:
    # Dropping or misattributing a slow request can skew the tail.
    if len(rows) != len(trace.requests):
        raise ValueError("backend must return one record per submitted request")
    for i, (req, row) in enumerate(zip(trace.requests, rows, strict=True)):
        if row.request_id != i or row.arrival_us != req.arrival_us:
            raise ValueError(f"backend result mismatch at request {i}")
        if row.status != "completed":
            continue
        if not row.worker or row.ttft_us is None or row.e2e_us is None:
            raise ValueError(f"incomplete measurement at request {i}")
        if not 0 <= row.ttft_us <= row.e2e_us:
            raise ValueError(f"invalid timing at request {i}")
        if (
            row.prompt_tokens != req.prompt_tokens
            or min(row.local_tokens, row.external_tokens) < 0
            or row.local_tokens + row.external_tokens > req.prompt_tokens
        ):
            raise ValueError(f"invalid token counts at request {i}")


def run(trace: Trace, backend: Backend, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    save_trace(trace, out / "trace.json")
    raw = out / "raw"
    raw.mkdir()
    measurement = backend.run(trace, raw)
    rows = sorted(measurement.rows, key=lambda row: row.request_id)
    validate(trace, rows)
    report = {
        "protocol": 1,
        "seed": trace.seed,
        "backend": measurement.metadata,
        "metrics": summarize(rows),
    }
    with (out / "results.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(asdict(row)), file=stream)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(Report(trace, rows, report).render(), encoding="utf-8")
    return report
