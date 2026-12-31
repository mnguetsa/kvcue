"""Offline checks for the optional AISim translator, verification and paired reporting."""

import json
from pathlib import Path
from uuid import UUID

import dynosim
import pytest

from kvcue.serving.dynosim import (
    BLOCK,
    HARDWARE,
    REPLICAS,
    comparisons,
    identify_dynamo,
    summarize,
    verify_control,
    workload,
)
from kvcue.serving.plan import Plan, schedule


def test_mooncake_preserves_prefixes_arrivals_and_pressure():
    plan = Plan(requests=32)
    trace = schedule(plan, 67, "busy-owner")
    rows = workload(trace)
    assert rows == workload(trace)
    by_id = {r["session_id"]: r for r in rows}
    assert len(by_id) == len(rows) == 16 + len(trace["pressure"]) + plan.requests
    assert rows == sorted(rows, key=lambda row: row["timestamp"])
    for i, request in enumerate(trace["demand"]):
        demand = by_id[f"demand-{i}"]
        published = by_id[f"prime-{request['prefix_group']}"]
        assert demand["timestamp"] - plan.publish_ms == request["arrival_us"] / 1000
        assert demand["input_length"] == len(demand["hash_ids"]) * BLOCK == 528
        assert demand["output_length"] == request["output_tokens"]
        assert demand["hash_ids"][:-1] == published["hash_ids"][:-1]
        assert demand["hash_ids"][-1] != published["hash_ids"][-1]
    for i, request in enumerate(trace["pressure"]):
        row = by_id[f"pressure-{i}"]
        assert row["timestamp"] == plan.publish_ms + request["at_ms"]
        assert (row["input_length"], row["output_length"]) == (128, 96)


def native(rows):
    # The native engine may return records in a different order than its input.
    records = []
    for row in reversed(rows):
        demand = row["session_id"].startswith("demand-")
        latency = 5 if demand else 250
        records.append(
            dict(
                session_id=row["session_id"],
                terminal_status="completed",
                terminal_time_ms=row["timestamp"] + latency + 1,
                arrival_time_ms=row["timestamp"],
                input_length=row["input_length"],
                output_length=row["output_length"],
                decode_worker_idx=0,
                first_admission_reused_input_tokens=512 if demand else 0,
                ttft_ms=latency,
                e2e_latency_ms=latency + 1,
            )
        )
    return dict(per_request=records, num_requests=len(rows), completed_requests=len(rows))


def test_background_does_not_count_as_foreground():
    plan = Plan(requests=8)
    rows = workload(schedule(plan, 67, "busy-owner"))
    metrics = summarize(native(rows), rows, 1, plan)
    assert metrics["completed"] == metrics["on_time"] == 8
    assert metrics["total_requests"] == 8 + 16 + 12
    assert metrics["ttft_ms"]["p99"] == 5
    assert metrics["local_reuse_pct"] == pytest.approx(100 * 512 / 528)
    assert metrics["demand_rps"] == pytest.approx(8 / 0.306)


@pytest.mark.parametrize(
    "change",
    [
        {"session_id": "prime-1"},
        {"arrival_time_ms": 1},
        {"terminal_status": "failed"},
        {"input_length": 530},
        {"output_length": 2},
        {"decode_worker_idx": 2},
        {"ttft_ms": float("nan")},
        {"first_admission_reused_input_tokens": 529},
    ],
)
def test_reject_incomplete_or_unmatched_records(change):
    plan = Plan(requests=4)
    rows = workload(schedule(plan, 67, "cross-client"))
    replay = native(rows)
    replay["per_request"][0].update(change)
    with pytest.raises(ValueError):
        summarize(replay, rows, 1, plan)


def test_paired_deltas_must_share_an_input():
    def row(seed, workers, value):
        return dict(
            scenario="cross-client",
            seed=seed,
            hardware=HARDWARE[0],
            workers=workers,
            trace_sha256=str(seed),
            ttft_ms=dict(p95=value),
        )

    results = [
        row(1, 1, 20),
        row(1, 2, 15),
        row(2, 1, 10),
        row(2, 2, 13),
        row(3, 1, 50),
        row(3, 2, 14),
    ]
    pair = comparisons(results)[0]
    assert pair["p95_delta_ms"] == {1: -5, 2: 3, 3: -36}
    assert pair["median_delta_ms"] == -5
    results[-1]["trace_sha256"] = "changed"
    with pytest.raises(ValueError, match="different inputs"):
        comparisons(results)


def test_fixed_diagnostic_does_not_compare_hardware(monkeypatch, tmp_path):
    provenance = dict(aggregated=dict(estimator="fixed", timing_source="configured"))
    with pytest.raises(ValueError, match="provenance"):
        dynosim.verify_timing(provenance, "sol")

    def replay(config, stack):
        assert stack == "engine"
        path = Path(config["traffic"]["source"]["paths"][0])
        assert config["traffic"]["load"]["type"] == "trace_timestamps"
        assert config["engine"]["workers"]["aggregated"]["timing"]["type"] == "fixed"
        data = native([json.loads(line) for line in path.read_text().splitlines()])
        return dict(**data, prediction_provenance=provenance)

    monkeypatch.setattr(dynosim, "version", lambda name: dynosim.VERSION)
    monkeypatch.setattr(dynosim, "replay", replay)
    root = tmp_path / "study"
    report = dynosim.run(root, Plan(requests=2), [67], "fixed")
    assert "No hardware prediction" in report
    assert all(hw not in report for hw in HARDWARE)
    data = json.loads((root / "summary.json").read_text())
    assert len(data["results"]) == 2 * len(REPLICAS)
    assert set(r["hardware"] for r in data["results"]) == {"fixed"}
    with pytest.raises(ValueError, match="distinct"):
        dynosim.run(root, Plan(), [67, 67], "sol")
    with pytest.raises(FileExistsError):
        dynosim.run(root, Plan(), [67], "fixed")


def unlabelled(rows):
    replay = native(rows)
    replay["coverage"] = dict(capture_per_request=True, per_request_records=len(rows))
    for i, row in enumerate(reversed(replay["per_request"]), 1):
        row.update(session_id=None, uuid=str(UUID(int=i)))
    return replay


def test_dynamo_uses_ordinal_not_completion_order():
    rows = workload(schedule(Plan(requests=4), 67, "busy-owner"))
    replay = unlabelled(rows)
    identify_dynamo(replay, rows)
    assert replay["per_request"][0]["session_id"] == rows[-1]["session_id"]
    replay["per_request"][0]["e2e_latency_ms"] += 4
    result = verify_control(replay, native(rows))
    assert result["max_e2e_delta_ms"] == 4
    assert result["median_e2e_delta_ms"] == 0
    replay["per_request"][0]["ttft_ms"] += 0.1
    with pytest.raises(ValueError, match="timing control"):
        verify_control(replay, native(rows))
    replay = unlabelled(rows)
    replay["per_request"][0]["uuid"] = str(UUID(int=1))
    with pytest.raises(ValueError, match="ordinal"):
        identify_dynamo(replay, rows)


def test_dynamo_uses_same_profile_and_verified_single_worker_control(monkeypatch, tmp_path):
    calls = []

    def replay(config, stack):
        engine = config["engine"]
        model = engine["ais_perf_model"][0]
        assert model["database_mode"] == "SOL" and model["fallback_policy"] == "deny"
        count = engine["workers"]["aggregated"]["parallelism"]["replicas"]
        path = Path(config["traffic"]["source"]["paths"][0])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        calls.append((stack, engine["hardware"], count))
        if stack == "dynamo":
            return unlabelled(rows)
        assert count == 1
        data = native(rows)
        data["prediction_provenance"] = dict(
            aggregated=dict(
                estimator="op_level",
                timing_source="aic",
                database_mode="SOL",
                data_version="0.32.0",
            )
        )
        return data

    def version(name):
        return dynosim.VERSION if name == "aisim" else "1.8.0"

    monkeypatch.setattr(dynosim, "version", version)
    monkeypatch.setattr(dynosim, "replay", replay)
    root = tmp_path / "study"
    report = dynosim.run(root, Plan(requests=10), [67], "sol", "dynamo")
    assert "Dynamo KV-aware" in report and "omits timing provenance" in report
    assert "Single-worker end-to-end latency" in report
    assert len(list(root.rglob("engine-control.json"))) == 4
    assert len(calls) == 2 * len(HARDWARE) * (1 + len(REPLICAS))
    for hw in HARDWARE:
        assert calls.count(("engine", hw, 1)) == 2
        for n in REPLICAS:
            assert calls.count(("dynamo", hw, n)) == 2
