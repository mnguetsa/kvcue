"""Exercise BLIS transfers, contention, real GPU prefix hits and demand fallback."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.experiments.reporting import compare
from kvcue.experiments.runner import run
from kvcue.experiments.workload import load_trace
from kvcue.report import load_report

ROOT = Path(__file__).resolve().parents[2]
BUSY = load_trace(ROOT / "configs/traces/busy-worker.json")
MULTI = load_trace(ROOT / "configs/traces/multi-client.json")
COMPETE = load_trace(ROOT / "configs/traces/competing-reads.json")


def simulate(path, trace=BUSY, mode="transfer", *, fault="none", expected=100):
    engine = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_TRANSFER", ".tools/blis-transfer")),
        ROOT / "configs/blis",
        2,
        SharedConfig(fault=fault),
        prefetch=mode != "off",
        routing=Routing("cache-aware", explain=True),
        preparation=mode if mode != "off" else "warmup",
        expected_lead_ms=expected,
    )
    run(trace, engine, path)
    r = load_report(path)
    assert r.metrics["completed"] == len(trace.requests)
    assert r.render() == (path / "report.md").read_text()
    assert len(json.loads((path / "raw/result.json").read_text())["request_rows"]) == len(
        trace.requests
    )
    return r


def events(path, name="hints"):
    return [json.loads(line) for line in (path / f"raw/{name}.jsonl").read_text().splitlines()]


def test_busy_source_retrieved_by_other_worker_without_inference(tmp_path):
    off = simulate(tmp_path / "off", mode="off")
    direct = simulate(tmp_path / "direct")
    adaptive = simulate(tmp_path / "adaptive", mode="adaptive")
    for mode in ("direct", "adaptive"):
        assert (tmp_path / mode / "raw/trace.csv").read_bytes() == (
            tmp_path / "off/raw/trace.csv"
        ).read_bytes()
        (e,) = events(tmp_path / mode)
        assert e["worker"] != e["source_worker"] and e["outcome"] == "local_match"
        assert e["dispatch_us"] < e["ready_us"] < BUSY.requests[-1].arrival_us
        assert e["installed_tokens"] == 256 and e["read_bytes"] == 40 * MIB
        decision = events(tmp_path / mode, "routing")[-1]
        assert decision["candidates"][e["worker"]]["prefix"] == pytest.approx(16 / 18)
    assert direct.rows == adaptive.rows
    assert direct.rows[-1].local_tokens == off.rows[-1].external_tokens == 256
    assert direct.rows[-1].ttft_us < off.rows[-1].ttft_us
    assert direct.prefetch["computed_prompt_tokens"] == direct.prefetch["output_tokens"] == 0
    assert direct.shared["disk_tokens"] == direct.shared["cross_client_bytes"] == 0
    assert "D2" in compare(off, direct, "off", "direct")
    again = simulate(tmp_path / "again")
    assert again.summary == direct.summary
    assert events(tmp_path / "again") == events(tmp_path / "direct")


def test_cross_client_reads_share_bandwidth_and_adaptive_skips_the_second(tmp_path):
    direct = simulate(tmp_path / "both", COMPETE)
    adaptive = simulate(tmp_path / "one", COMPETE, "adaptive")
    first, second = events(tmp_path / "both")
    assert first["dispatch_us"] < second["dispatch_us"] < first["ready_us"]
    assert first["ready_us"] - first["dispatch_us"] > first["estimated_us"]
    assert direct.prefetch["cross_client_matches"] == 2
    assert direct.prefetch["cross_client_bytes"] == 80 * MIB
    assert adaptive.prefetch["decisions"] == {"transfer": 1, "link_busy": 1}
    assert adaptive.prefetch["cross_client_bytes"] == 40 * MIB
    assert events(tmp_path / "one")[0]["ready_us"] < first["ready_us"]


def test_local_hits_and_private_foreign_prefixes_never_issue_a_copy(tmp_path):
    local = simulate(tmp_path / "local", MULTI)
    private = simulate(tmp_path / "private", replace(MULTI, public_prefixes=()))
    assert local.prefetch["outcomes"] == {"local": 2}
    assert private.prefetch["outcomes"] == {"unknown_prefix": 2}
    assert local.prefetch["read_bytes"] == private.prefetch["read_bytes"] == 0
    assert private.metrics["reused_local_tokens"] == private.metrics["reused_external_tokens"] == 0


@pytest.mark.parametrize(
    ("fault", "decision"), [("offline", "unavailable"), ("corrupt", "invalid")]
)
def test_failed_shared_read_never_installs_a_prefix(tmp_path, fault, decision):
    r = simulate(tmp_path / fault, fault=fault)
    assert r.prefetch["outcomes"] == {decision: 1}
    assert r.prefetch["installed_tokens"] == 0
    assert r.rows[-1].local_tokens == r.rows[-1].external_tokens == 0


@pytest.mark.parametrize(("cancel", "volume"), [(400500, 0), (403000, 40 * MIB)])
def test_cancel_before_dispatch_or_during_copy(tmp_path, cancel, volume):
    trace = replace(BUSY, hints=(replace(BUSY.hints[0], cancel_us=cancel),))
    r = simulate(tmp_path / "cancel", trace)
    assert r.prefetch["read_bytes"] == r.prefetch["unmatched_read_bytes"] == volume
    assert r.prefetch["installed_tokens"] == 0
    assert r.prefetch["outcomes"] == {"cancelled": 1}
    assert r.rows[-1].external_tokens == 256


def test_cancelled_copy_still_consumes_link_and_suppresses_duplicate(tmp_path):
    a, b = COMPETE.hints
    trace = replace(
        COMPETE,
        hints=(
            replace(a, cancel_us=602000),
            replace(b, source_id=a.source_id, arrival_us=602001, request_id=None),
        ),
    )
    result = simulate(tmp_path / "duplicate", trace)
    assert result.prefetch["outcomes"] == {"cancelled": 1, "duplicate": 1}
    assert result.prefetch["read_bytes"] == 40 * MIB
    assert result.prefetch["installed_tokens"] == 0


def test_sub_block_prefix_is_no_op(tmp_path):
    trace = replace(MULTI, requests=tuple(replace(r, prefix_tokens=8) for r in MULTI.requests))
    result = simulate(tmp_path / "short", trace)
    assert result.prefetch["outcomes"] == {"no_full_block": 2}
    assert result.prefetch["read_bytes"] == 0
    assert result.rows == simulate(tmp_path / "off", trace, mode="off").rows


def test_estimated_lead_is_independent_of_actual_demand(tmp_path):
    adaptive = simulate(tmp_path / "short", mode="adaptive", expected=5)
    assert adaptive.prefetch["decisions"] == {"short_lead": 1}
    assert adaptive.rows[-1].external_tokens == 256
    trace = replace(BUSY, hints=(replace(BUSY.hints[0], arrival_us=598000),))
    late = simulate(tmp_path / "late", trace, mode="adaptive", expected=100)
    assert late.prefetch["outcomes"] == {"expired": 1}
    assert late.prefetch["unmatched_read_bytes"] == 40 * MIB
    assert late.prefetch["installed_tokens"] == 0


def test_old_binary_cannot_silently_run_direct_mode(tmp_path):
    backend = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")),
        ROOT / "configs/blis",
        2,
        SharedConfig(),
        prefetch=True,
        preparation="transfer",
    )
    with pytest.raises(ValueError, match="setup-transfer"):
        run(BUSY, backend, tmp_path / "bad")
