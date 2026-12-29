"""Variant B checks use the real, instrumented BLIS engine and its virtual clock."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.experiments.runner import run
from kvcue.experiments.workload import load_trace
from kvcue.report import load_report

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "configs/traces/cross-worker.json"


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "kvcue.cli", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def simulate(out, *args, trace=PROBE, shared=True):
    response = invoke(*(["--shared"] if shared else []), "--trace", trace, "--out", out, *args)
    assert response.returncode == 0, response.stderr
    report = load_report(out)
    assert report.summary == json.loads(response.stdout)
    assert report.render() == (out / "report.md").read_text()
    return report


def test_demand_retrieval_uses_another_worker_and_pays_for_all_tp_shards(tmp_path):
    local = simulate(tmp_path / "a", shared=False)
    shared = simulate(tmp_path / "b")
    assert (
        [r.worker for r in local.rows]
        == [r.worker for r in shared.rows]
        == [
            "instance_0",
            "instance_1",
        ]
    )
    assert local.trace == shared.trace
    for filename in ("scenario.yaml", "load-only.yaml", "trace.csv"):
        assert (tmp_path / "a/raw" / filename).read_bytes() == (
            tmp_path / "b/raw" / filename
        ).read_bytes()
    assert local.metrics["uncached_prompt_tokens"] == 576
    assert shared.metrics["uncached_prompt_tokens"] == 320
    assert [r.external_tokens for r in shared.rows] == [0, 256]
    assert shared.shared["disk_tokens"] == 256
    assert shared.shared["host_tokens"] == 0
    assert shared.shared["cross_worker_bytes"] == shared.shared["read_bytes"] == 40 * MIB
    assert shared.shared["cross_worker_reads"] == 1
    # 40 MiB at the pinned Gen4 coefficient of 7,000 bytes/us takes ~5,992 us.
    assert shared.shared["read_job_us"] >= 40 * MIB // 7000
    events = [
        json.loads(line) for line in (tmp_path / "b/raw/storage.jsonl").read_text().splitlines()
    ]
    read = next(e for e in events if e["op"] == "read")
    assert read["worker"] == "instance_1" and read["source_blocks"] == {"instance_0": 16}
    assert events[0]["now_us"] <= read["submitted_us"] < read["now_us"]
    slow = simulate(tmp_path / "slow", "--device", "sata_ssd")
    assert slow.shared["disk_tokens"] == 256
    assert slow.shared["read_job_us"] > shared.shared["read_job_us"]
    assert slow.rows[1].ttft_us > shared.rows[1].ttft_us


@pytest.mark.parametrize(
    ("flag", "value", "counter"),
    [
        ("--shared-mib", "1", "rejected_stores"),
        ("--fault", "offline", "rejected_stores"),
        ("--fault", "corrupt", "invalid_reads"),
    ],
)
def test_failed_storage_falls_back_to_full_prefill(tmp_path, flag, value, counter):
    report = simulate(tmp_path / "fault", flag, value)
    assert report.shared[counter] > 0
    assert report.metrics["completed"] == 2
    assert report.metrics["uncached_prompt_tokens"] == 576
    assert report.shared["cross_worker_reads"] == 0
    if value == "corrupt":
        assert report.shared["read_bytes"] == 40 * MIB
        assert report.shared["loaded_bytes"] == 0
    else:
        assert report.shared["peak_bytes"] == 0


def test_smaller_budget_evicts_and_replays_identically(tmp_path):
    small = tmp_path / "small"
    generated = invoke("--shared", "--shared-mib", "64", "--requests", "100", "--out", small)
    assert generated.returncode == 0, generated.stderr
    trace = small / "trace.json"
    replay = simulate(tmp_path / "repeat", "--shared-mib", "64", trace=trace)
    full = simulate(tmp_path / "full", trace=trace)
    assert 0 < replay.shared["peak_bytes"] <= 64 * MIB < full.shared["peak_bytes"]
    assert replay.shared["evictions"] > 0
    assert full.shared["disk_tokens"] > replay.shared["disk_tokens"]
    for filename in ("raw/storage.jsonl", "results.jsonl", "summary.json", "report.md"):
        assert (small / filename).read_bytes() == (tmp_path / "repeat" / filename).read_bytes()


def test_rejects_plain_binary_and_unintended_baseline_flags():
    result = invoke("--shared", "--blis", os.getenv("KVCUE_BLIS", ".tools/blis"))
    assert result.returncode and "make setup-shared" in result.stderr
    result = invoke("--shared-mib", "512")
    assert result.returncode and "require --shared" in result.stderr


def test_different_prefix_with_the_same_length_has_no_hit(tmp_path):
    data = json.loads(PROBE.read_text())
    data["requests"][1]["prefix_group"] += 1
    trace = tmp_path / "different.json"
    trace.write_text(json.dumps(data))
    report = simulate(tmp_path / "different", trace=trace)
    assert report.shared["cross_worker_reads"] == report.shared["disk_tokens"] == 0
    assert report.metrics["uncached_prompt_tokens"] == 576


def test_short_request_with_no_full_blocks_can_finish_without_storage_events(tmp_path):
    data = json.loads(PROBE.read_text())
    data["requests"] = data["requests"][:1]
    data["requests"][0].update(prefix_tokens=0, suffix_tokens=1, output_tokens=1)
    trace = tmp_path / "short.json"
    trace.write_text(json.dumps(data))
    report = simulate(tmp_path / "short", trace=trace)
    assert report.metrics["completed"] == 1
    assert report.shared["read_jobs"] == report.shared["store_jobs"] == 0
    assert report.shared["peak_bytes"] == 0


def test_host_hits_are_distinct_from_shared_storage(tmp_path):
    output = tmp_path / "host"
    result = invoke("--shared", "--host-mib", "1024", "--requests", "100", "--out", output)
    assert result.returncode == 0, result.stderr
    report = load_report(output)
    host = report.shared["host_tokens"]
    disk = report.shared["disk_tokens"]
    assert host > 0 and disk > 0
    assert host + disk == report.metrics["reused_external_tokens"]


def test_fast_read_control_changes_isolated_read_timing(tmp_path):
    normal = simulate(tmp_path / "normal")
    fast = tmp_path / "fast"
    overlay = ROOT / "configs/diagnostics/fast-read"
    backend = BlisBackend(
        Path(os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")),
        ROOT / "configs/blis",
        2,
        SharedConfig(),
        registry_overlay=overlay,
    )
    run(load_trace(PROBE), backend, fast)
    control = load_report(fast)
    assert "BLIS overlay fast-read" in control.render()
    coefficient = Path("coefficients/cost-model-offload-tiers.yaml")
    assert (fast / "raw/overlay" / coefficient).read_bytes() == (overlay / coefficient).read_bytes()
    assert normal.shared["read_bytes"] == control.shared["read_bytes"] == 40 * MIB
    assert normal.shared["disk_tokens"] == control.shared["disk_tokens"] == 256
    assert normal.shared["read_job_us"] > control.shared["read_job_us"]
    assert normal.rows[1].ttft_us > control.rows[1].ttft_us
