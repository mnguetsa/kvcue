"""Check decisions inside BLIS, including the placement of speculative work."""

import json
import os
import subprocess
import sys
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
MULTI = load_trace(ROOT / "configs/traces/multi-client.json")
BUSY = load_trace(ROOT / "configs/traces/busy-worker.json")


def simulate(
    out, trace=MULTI, name="cache-aware", *, hints=False, delay=0, config=ROOT / "configs/blis"
):
    engine = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")),
        config,
        2,
        SharedConfig(),
        prefetch=hints,
        routing=Routing(name, delay, True),
    )
    run(trace, engine, out)
    report = load_report(out)
    assert report.metrics["completed"] == len(trace.requests)
    assert report.routing["name"] == name
    assert report.render() == (out / "report.md").read_text()
    records = [json.loads(line) for line in (out / "raw/routing.jsonl").read_text().splitlines()]
    assert len(records) == len(trace.requests) + report.prefetch.get("dispatched", 0)
    for r in records:
        scores = r["candidates"]
        # The embedded utilization detector may filter a worker before scoring.
        assert 1 <= len(scores) <= 2
        assert scores[r["worker"]]["score"] == pytest.approx(
            max(c["score"] for c in scores.values())
        )
    return report, {r["request_id"]: r for r in records}


def test_cache_routing_uses_published_blocks_and_preserves_input(tmp_path):
    baseline, _ = simulate(tmp_path / "base", name="load-only")
    queued, _ = simulate(tmp_path / "queue", name="load-queue")
    routed, events = simulate(tmp_path / "route")
    assert baseline.rows == queued.rows
    assert queued.shared["read_bytes"] == 80 * MIB
    assert routed.shared["read_bytes"] == 0
    for i, source in [(2, 1), (3, 0)]:
        row = routed.rows[i]
        assert row.worker == routed.rows[source].worker != baseline.rows[i].worker
        assert row.local_tokens == 256 and row.ttft_us < baseline.rows[i].ttft_us
        assert events[i]["candidates"][row.worker]["prefix"] == pytest.approx(16 / 18)
    for f in ("trace.json", "raw/trace.csv", "raw/scenario.yaml", "raw/shared.yaml"):
        assert (tmp_path / "route" / f).read_bytes() == (tmp_path / "base" / f).read_bytes()
    assert "2/4 requests" in compare(baseline, routed, "base", "route")
    repeated, _ = simulate(tmp_path / "again", config=tmp_path / "route/raw")
    assert repeated.rows == routed.rows
    for f in ("summary.json", "raw/routing.jsonl", "raw/routed.yaml", "raw/picker.yaml"):
        assert (tmp_path / "route" / f).read_bytes() == (tmp_path / "again" / f).read_bytes()


def test_busy_worker_can_lose_despite_cache_hit(tmp_path):
    balanced, events = simulate(tmp_path / "balanced", BUSY)
    sticky, local_events = simulate(tmp_path / "sticky", BUSY, "locality-first")
    candidate = events[25]["candidates"]
    assert len(candidate) == 2
    assert candidate["instance_0"]["prefix"] > candidate["instance_1"]["prefix"]
    assert candidate["instance_0"]["in_flight"] == 12
    assert candidate["instance_1"]["queue"] > candidate["instance_0"]["queue"]
    assert events[25]["worker"] == "instance_1"
    assert local_events[25]["worker"] == "instance_0"
    assert sticky.rows[-1].ttft_us > balanced.rows[-1].ttft_us
    hinted, events = simulate(tmp_path / "hints", BUSY, hints=True)
    assert events[26]["kind"] == "warmup" and events[25]["kind"] == "demand"
    assert events[26]["worker"] == events[25]["worker"] == "instance_1"
    assert events[26]["external_tokens"] == events[25]["local_tokens"] == 256
    assert hinted.prefetch["outcomes"] == {"local_match": 1}
    assert hinted.rows[-1].ttft_us < balanced.rows[-1].ttft_us
    assert "D · KVCue" in hinted.render()


def test_unseen_or_private_prefix_cannot_attract_a_route(tmp_path):
    delayed, events = simulate(tmp_path / "delayed", delay=700_000)
    assert delayed.shared["disk_tokens"] == 512
    assert all(c["prefix"] == 0 for e in events.values() for c in e["candidates"].values())
    private, events = simulate(tmp_path / "private", replace(MULTI, public_prefixes=()), hints=True)
    assert private.prefetch["dispatched"] == 0
    assert private.metrics["reused_local_tokens"] == private.metrics["reused_external_tokens"] == 0
    assert all(c["prefix"] == 0 for e in events.values() for c in e["candidates"].values())


def test_three_clients_request_one_public_prefix(tmp_path):
    trace = load_trace(ROOT / "configs/traces/hot-prefix.json")
    report, events = simulate(tmp_path / "hot", trace, hints=True)
    assert report.prefetch["outcomes"] == {"duplicate": 2, "local_match": 1}
    assert report.prefetch["dispatched"] == 1
    holder = report.rows[0].worker
    assert events[1]["worker"] == events[3]["worker"] == holder
    assert events[2]["worker"] != holder
    assert events[2]["candidates"][holder]["in_flight"] == 1
    assert report.rows[2].external_tokens == 256
    assert report.shared["cross_client_bytes"] == 40 * MIB


def test_routing_is_independent_of_storage_and_prefetch(tmp_path):
    out = tmp_path / "local"
    response = subprocess.run(
        [
            sys.executable,
            "-m",
            "kvcue.cli",
            "--trace",
            "configs/traces/cross-worker.json",
            "--routing",
            "cache-aware",
            "--out",
            out,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert response.returncode == 0, response.stderr
    local = load_report(out)
    assert not local.prefetch and not local.shared
    assert local.rows[1].worker == local.rows[0].worker
    assert local.rows[1].local_tokens == 256
    assert not (out / "raw/routing.jsonl").exists()
