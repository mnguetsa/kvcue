"""Offline contracts for live Mocker startup and measurement attribution."""

from unittest.mock import patch

import mocker
import pytest

from kvcue.serving.mocker import MODES, analyze, measure, report
from kvcue.serving.plan import CHUNK, Plan, schedule


def test_independent_worker_ports_and_router_configuration(tmp_path):
    for mode in MODES:
        (front, _), (left, first), (right, second) = mocker.commands(tmp_path, mode)
        assert front[2] == "dynamo.frontend"
        assert front[front.index("--router-mode") + 1] == mode
        assert left == right and left[2] == "dynamo.mocker"
        assert left[left.index("--model-path") + 1] == str(tmp_path)
        assert left[left.index("--max-num-seqs") + 1] == "8"
        assert left[left.index("--block-size") + 1] == "16"
        assert "--enable-prefix-caching" in left
        assert first["DYN_SYSTEM_PORT"] != second["DYN_SYSTEM_PORT"]


def test_child_exit_tears_down_only_started_processes(tmp_path):
    with patch.object(mocker.subprocess, "Popen") as start:
        engine = start.return_value
        engine.poll.return_value = None
        start.side_effect = [engine, OSError("no port")]
        with pytest.raises(OSError, match="no port"), mocker.services(tmp_path, "kv"):
            pytest.fail("No measurement should start")
        engine.terminate.assert_called_once()
        engine.wait.assert_called_once()


def results():
    trace = schedule(Plan(requests=4), 67, "busy-owner")
    records = dict(
        hints=[],
        samples=[{"workers": {"1": {"vllm:num_requests_waiting": 3}, "2": {}}}],
        demand=[
            dict(
                index=i,
                scheduled_ms=r["arrival_us"] / 1000,
                lag_ms=0.1,
                worker=str(i % 2 + 1),
                cached_tokens=[512, None, 200, 0][i],
                ttft_ms=10 + i,
                status="ok",
                ttft_source="completion_token_ids",
            )
            for i, r in enumerate(trace["demand"])
        ],
        pressure=[
            dict(index=i, scheduled_ms=r["at_ms"], worker="1", status="ok")
            for i, r in enumerate(trace["pressure"])
        ],
    )
    return trace, records


def test_present_hits_missing_counters_and_failures_are_distinct():
    trace, records = results()
    records["demand"][-1]["status"] = "error"
    row = analyze(trace, records, ("1", "2"), [])
    assert (row["submitted"], row["errors"]) == (4, 1)
    assert (row["owner_routes"], row["alternate_routes"]) == (2, 1)
    assert (row["cache_observations"], row["full_prefix_hits"]) == (2, 1)
    assert row["owner_peak_waiting"] == 3 and row["p95_ms"] == 12
    assert row["pressure_submitted"] == 12 and row["pressure_errors"] == 0
    text = report([dict(seed=67, scenario="busy-owner", mode="kv", **row)])
    assert "No GPU" in text
    assert len({line.count("|") for line in text.splitlines() if line.startswith("|")}) == 1


def test_pressure_must_target_owner():
    trace, records = results()
    records["pressure"][0]["worker"] = "2"
    with pytest.raises(ValueError, match="route"):
        analyze(trace, records, ("1", "2"), [])


def test_refuse_probe_that_shares_state_across_workers(tmp_path):
    trace, _ = results()
    with patch.object(mocker, "Dynamo") as client:
        client.generate.side_effect = [
            {"worker": worker, "cached_tokens": count}
            for worker, count in (("1", 0), ("1", CHUNK), ("2", CHUNK))
        ]
        with pytest.raises(RuntimeError, match="cold worker"):
            measure(tmp_path, trace, client, lambda: {"1": {}, "2": {}})
    assert (tmp_path / "probe.json").exists()
    assert not (tmp_path / "observations.json").exists()
