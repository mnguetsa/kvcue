"""Use real BLIS schedules, native token counts and the shared filesystem log."""

import csv
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.experiments.reporting import compare
from kvcue.experiments.runner import run
from kvcue.experiments.workload import load_trace
from kvcue.report import load_report

ROOT = Path(__file__).resolve().parents[2]
MULTI = load_trace(ROOT / "configs/traces/multi-client.json")
BUSY = load_trace(ROOT / "configs/traces/busy-worker.json")


def simulate(out, trace, *, shared=True, hints=True, fault="none"):
    binary = (
        os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")
        if shared
        else os.getenv("KVCUE_BLIS", ".tools/blis")
    )
    backend = BlisBackend(
        Path(binary),
        ROOT / "configs/blis",
        2,
        SharedConfig(fault=fault) if shared else None,
        prefetch=hints,
    )
    run(trace, backend, out)
    report = load_report(out)
    assert report.trace == trace
    assert report.metrics["completed"] == report.metrics["submitted"] == len(trace.requests)
    assert report.render() == (out / "report.md").read_text()
    if shared:
        assert report.metrics["reused_external_tokens"] == (
            report.shared["disk_tokens"] + report.shared["host_tokens"]
        )
    return report


def events(run_dir, filename="hints"):
    return [json.loads(row) for row in (run_dir / f"raw/{filename}.jsonl").read_text().splitlines()]


def test_two_clients_load_each_others_prefix_before_demand(tmp_path):
    a, b = tmp_path / "off", tmp_path / "on"
    off = simulate(a, MULTI, hints=False)
    on = simulate(b, MULTI)
    assert "Warm-up read bytes" in compare(off, on, "off", "on")
    assert on.prefetch["clients"] == on.prefetch["cross_client_matches"] == 2
    assert on.prefetch["outcomes"] == {"local_match": 2}
    assert on.prefetch["computed_prompt_tokens"] == 2
    assert on.prefetch["external_tokens"] == off.shared["disk_tokens"] == 512
    assert on.shared["disk_tokens"] == 0
    assert on.shared["cross_client_bytes"] == on.prefetch["read_bytes"] == 80 * MIB
    assert on.shared["read_bytes"] == off.shared["read_bytes"]
    for event in events(b):
        i = event["demand_id"]
        assert event["ready_us"] < on.rows[i].arrival_us
        assert event["worker"] == on.rows[i].worker == off.rows[i].worker
        assert event["worker"] != event["source_worker"]
        assert on.rows[i].local_tokens == off.rows[i].external_tokens == 256
        assert on.rows[i].ttft_us < off.rows[i].ttft_us
    reads = [e for e in events(b, "storage") if e["op"] == "read"]
    assert {e["client_id"]: e["source_clients"] for e in reads} == {
        "alpha": {"beta": 16},
        "beta": {"alpha": 16},
    }
    with (a / "raw/trace.csv").open() as left, (b / "raw/trace.csv").open() as right:
        assert list(csv.DictReader(left)) == [
            row for row in csv.DictReader(right) if int(row["request_id"]) < 4
        ]
    repeat = tmp_path / "repeat"
    simulate(repeat, load_trace(b / "trace.json"))
    for filename in ("results.jsonl", "summary.json", "raw/hints.jsonl", "raw/storage.jsonl"):
        assert (b / filename).read_bytes() == (repeat / filename).read_bytes()


def test_private_prefix_isolated_even_with_identical_group_number(tmp_path):
    report = simulate(tmp_path / "private", replace(MULTI, public_prefixes=()))
    assert report.prefetch["outcomes"] == {"unknown_prefix": 2}
    assert report.prefetch["dispatched"] == report.shared["cross_client_bytes"] == 0
    assert all(r.local_tokens == r.external_tokens == 0 for r in report.rows)
    assert report.prefixes.repeats == 0


def test_busy_source_worker_is_bypassed_without_cross_client_access(tmp_path):
    off = simulate(tmp_path / "off", BUSY, hints=False)
    on = simulate(tmp_path / "on", BUSY)
    (event,) = events(tmp_path / "on")
    assert event["source_outstanding"] > event["source_awaiting_schedule"] > 0
    assert event["target_outstanding"] == 0 and event["outcome"] == "local_match"
    assert event["worker"] != event["source_worker"]
    assert event["worker"] == off.rows[-1].worker == on.rows[-1].worker
    assert on.shared["cross_worker_bytes"] == 40 * MIB
    assert on.shared["cross_client_bytes"] == 0
    assert on.rows[-1].ttft_us < off.rows[-1].ttft_us


def test_local_control_counts_speculative_prefill(tmp_path):
    report = simulate(tmp_path / "local", MULTI, shared=False)
    assert report.prefetch["read_bytes"] == report.prefetch["external_tokens"] == 0
    assert report.prefetch["computed_prompt_tokens"] == 514
    assert report.prefetch["outcomes"] == {"local_match": 2}


@pytest.mark.parametrize(
    ("changes", "status", "issued"),
    [
        ({"cancel_us": 400_500}, "cancelled", 0),
        ({"cancel_us": 421_000}, "cancelled", 1),
        ({"ttl_us": 20_000}, "expired", 1),
        ({"arrival_us": 581_000}, "late", 1),
        ({"arrival_us": 601_000}, "late", 0),
    ],
)
def test_demand_survives_cancellation_expiry_and_late_hints(tmp_path, changes, status, issued):
    hint = replace(BUSY.hints[0], **changes)
    report = simulate(tmp_path / "run", replace(BUSY, hints=(hint,)))
    assert report.prefetch["outcomes"] == {status: 1}
    assert report.prefetch["dispatched"] == issued
    assert report.prefetch["completed"] == 0
    assert report.prefetch["unmatched_read_bytes"] == report.prefetch["read_bytes"]
    assert report.rows[-1].external_tokens == 256
    if issued:
        assert events(tmp_path / "run")[0]["status"] == "timed_out"


def test_missing_hints_wrong_prefix_and_failed_store(tmp_path):
    plain = simulate(tmp_path / "plain", replace(MULTI, hints=()))
    assert plain.prefetch["dispatched"] == 0
    changed = (*MULTI.requests[:-1], replace(MULTI.requests[-1], prefix_group=99))
    mismatch = simulate(tmp_path / "changed", replace(MULTI, requests=changed))
    assert mismatch.prefetch["outcomes"]["mismatch"] == 1
    assert mismatch.rows[-1].external_tokens == mismatch.rows[-1].local_tokens == 0
    offline = simulate(tmp_path / "offline", MULTI, fault="offline")
    assert offline.prefetch["cross_client_matches"] == offline.prefetch["external_tokens"] == 0
    assert offline.prefetch["computed_prompt_tokens"] == 514
