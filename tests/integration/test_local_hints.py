"""Exercise the local-only study using the standard BLIS binary."""

import subprocess
import sys
from pathlib import Path
from statistics import mean

from kvcue.experiments.workload import generate_clients, load_trace
from kvcue.report import load_report

ROOT = Path(__file__).resolve().parents[2]


def test_local_hints_replays_matched_demand_and_reports_paired_tails(tmp_path):
    out = tmp_path / "study"
    command = [sys.executable, "scripts/study_local_hints.py", "--out", out, "--seeds", "42", "43"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    table = (out / "report.md").read_text()
    assert result.stdout == table
    assert "Simulated local KV" in table

    def check_pair(name, trace):
        off, on = (load_report(out / name / arm) for arm in ("off", "on"))
        for report in (off, on):
            assert report.trace == trace
            assert report.routing["name"] == "cache-aware"
            assert not report.shared
            assert report.metrics["completed"] == len(trace.requests)
            assert report.metrics["reused_external_tokens"] == 0
        assert not off.prefetch
        assert on.prefetch["external_tokens"] == 0
        assert on.prefetch["dispatched"] > 0
        warm = on.prefetch["computed_prompt_tokens"]
        matches = on.prefetch["outcomes"]["local_match"]
        row = next(line for line in table.splitlines() if f"({name}/on/report.md)" in line)
        assert f"| {warm} | {matches} |" in row
        return off, on

    for name in ("multi-client", "busy-worker"):
        trace = load_trace(ROOT / "configs/traces" / f"{name}.json")
        for report in check_pair(name, trace):
            for h in trace.hints:
                assert f"#{h.request_id} {report.rows[h.request_id].ttft_us / 1000:.3f}" in table

    for lead in (100, 200):
        pairs = [
            check_pair(f"seed-{seed}-{lead}ms", generate_clients(seed, 1000, 8, lead))
            for seed in (42, 43)
        ]
        for p in ("p95", "p99"):
            off = mean(a.metrics["ttft_us"][p] for a, _ in pairs) / 1000
            on = mean(b.metrics["ttft_us"][p] for _, b in pairs) / 1000
            assert f"| {lead} ms | {p} | {off:.3f} | {on:.3f} | {on - off:+.3f} |" in table

    repeat = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=10)
    assert repeat.returncode != 0
    assert (out / "report.md").read_text() == table


def test_repeated_seed_would_double_count_demand(tmp_path):
    out = tmp_path / "study"
    command = [sys.executable, "scripts/study_local_hints.py", "--out", out, "--seeds", "42", "42"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "seeds must be distinct" in result.stderr
    assert not out.exists()
