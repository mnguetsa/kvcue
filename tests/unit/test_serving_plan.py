"""Serving decisions and planned inputs need no GPU, clock or network."""

from dataclasses import replace

import pytest

from kvcue.serving.metrics import changes, parse
from kvcue.serving.plan import CHUNK, KV_BYTES_PER_TOKEN, Plan, schedule, tokens
from kvcue.serving.run import Admission


def test_paired_arrivals_ownership_and_history_only_forecast():
    plan = Plan(requests=52)
    free, busy = [schedule(plan, 67, scenario) for scenario in ("cross-client", "busy-owner")]
    assert free == schedule(plan, 67, "cross-client")
    assert not free["pressure"] and busy["pressure"]
    for trace in (free, busy):
        publisher = trace["publishers"]
        assert {r["client_id"] for r in trace["demand"]} == {f"client-{i}" for i in range(8)}
        assert any("cancel_ms" in h for h in trace["client"])
        for request in trace["demand"]:
            same = publisher[request["prefix_group"]] == request["client_id"]
            assert same == (trace is busy)
        assert trace["server"]
        for h in trace["server"]:
            history = [
                r
                for r in trace["demand"]
                if r["arrival_us"] < h["at_ms"] * 1000 and r["client_id"] == h["client"]
            ]
            assert len(history) >= 2 and history[-1]["prefix_group"] == h["group"]
        assert all(
            trace["demand"][i]["arrival_us"] == trace["demand"][i + 1]["arrival_us"]
            for i in range(0, plan.requests, 2)
        )
    assert tokens(1, "prefix", 1, 2 * CHUNK)[:CHUNK] == tokens(1, "prefix", 1, CHUNK)
    assert tokens(1, "prefix", 1, CHUNK) != tokens(1, "suffix", 1, CHUNK)


@pytest.mark.parametrize(
    "changes",
    [
        dict(slots=9),
        dict(lead_ms=500),
        dict(requests=0),
        dict(prefix_tokens=257),
        dict(rate_mib_s=False),
        dict(pair_gap_ms=-100),
    ],
)
def test_bad_plan(changes):
    with pytest.raises(ValueError):
        replace(Plan(), **changes)


def test_late_duplicate_and_budget_credits():
    plan = Plan(prefix_tokens=CHUNK, rate_mib_s=28, burst_mib=28)
    gate = Admission(plan)
    assert gate.admit(500, 0, 1, "a") == "expired"
    assert gate.admit(501, 500, 1, "a") == "dispatch"
    assert gate.admit(501, 500, 1, "b") == "duplicate"
    assert gate.admit(501, 500, 2, "a") == "capacity"
    gate.finish(1, 1000, True)
    assert gate.admit(999, 500, 1, "b") == "duplicate"
    assert gate.admit(1000, 800, 1, "a") == "bandwidth"
    assert gate.admit(1501, 1500, 1, "b") == "dispatch"
    gate.finish(1, 2000, False)
    assert gate.budget.spent == 2 * KV_BYTES_PER_TOKEN * CHUNK
    assert gate.admit(1502, 1500, 1, "b") == "bandwidth"


def test_mp_unit_suffixes_and_first_transfer():
    _, values = parse(
        'lmcache_mp_l2_store_completed_objects_chunks_total{l2_name="fs"} 3.0\n'
        'lmcache_mp_l2_prefetch_load_completed_chunks_total{l2_name="fs"} 2.0\n'
        "lmcache_mp_l1_evicted_chunks_total 1.0\n"
        "lmcache_mp_l2_usage_bytes 8192.0\n",
        engine=False,
    )
    assert changes({"node": {}}, {"node": values})["node"] == {
        "lmcache_mp_l2_store_completed_objects_chunks_total": 3,
        "lmcache_mp_l2_prefetch_load_completed_chunks_total": 2,
        "lmcache_mp_l1_evicted_chunks_total": 1,
    }


def test_metric_labels_counters_and_resets():
    worker, values = parse(
        'vllm:lmcache_mp_kv_events_buffered{worker_id="9123456789876543210"} 2\n'
        "# TYPE vllm:request_success_total counter\n"
        'vllm:request_success_total{reason="stop",worker_id="10"} 3\n'
        'vllm:request_success_total{reason="length",worker_id="10"} 2\n'
        'vllm:num_requests_waiting{worker_id="10"} 3\n',
        engine=True,
    )
    assert worker == "16" and values["vllm:request_success_total"] == 5
    assert changes({worker: {}}, {worker: values}) == {"16": {"vllm:request_success_total": 5}}
    with pytest.raises(RuntimeError, match="reset"):
        changes({worker: values}, {worker: {}})
    with pytest.raises(RuntimeError, match="changed"):
        changes({"1": {}}, {"2": {}})
    with pytest.raises(RuntimeError, match="one Dynamo"):
        parse("vllm:test 0", engine=True)
