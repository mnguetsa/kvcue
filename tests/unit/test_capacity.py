"""Controls and event attribution for the shared capacity sweep."""

import json
from dataclasses import replace

import pytest

from kvcue.contracts import Result
from kvcue.experiments.capacity import Plan
from kvcue.experiments.metrics import summarize
from kvcue.experiments.paired import measure
from kvcue.experiments.reporting import Report
from kvcue.experiments.workload import generate_clients


@pytest.mark.parametrize(
    "options",
    [
        {"seeds": ()},
        {"seeds": (-1,)},
        {"seeds": (2**63,)},
        {"seeds": (17, 17)},
        {"capacities_mib": ()},
        {"capacities_mib": (0,)},
        {"capacities_mib": (512, 512)},
        {"requests": 0},
    ],
)
def test_invalid_plan(options):
    with pytest.raises(ValueError):
        Plan(**options)


def test_local_controls_once_and_paired_shared_variants():
    cases = list(Plan().cases())
    assert [v.name for mib, v in cases if not mib] == ["A", "A+routing", "C"]
    assert len(cases) == 33
    controls = {}
    for mib, variant in cases:
        if variant.control:
            assert controls[mib, variant.control] == variant.routing
        else:
            assert variant.preparation == "off"
            controls[mib, variant.name] = variant.routing


def test_available_skips_new_hits_and_shorter_queue_are_distinct(tmp_path):
    trace = generate_clients(42, 4, 8)
    rows = [
        Result(i, req.arrival_us, "completed", "w1", 150_000, 0, 180_000, req.prompt_tokens)
        for i, req in enumerate(trace.requests)
    ]
    control_rows = [replace(rows[0], local_tokens=256), *rows[1:]]
    control = Report(trace, control_rows, {"metrics": summarize(control_rows)})
    rows[0] = replace(rows[0], local_tokens=256)
    rows[1] = replace(rows[1], local_tokens=256, ttft_us=151_000, scheduling_delay_us=100_000)
    stats = {
        "mode": "adaptive",
        "admitted": 4,
        "decisions": {"transfer": 2, "link_busy": 1, "unavailable": 1},
        "dispatched": 2,
        "completed": 2,
        "outcomes": {"local_match": 2, "link_busy": 1, "unavailable": 1},
        "cross_client_matches": 1,
    }
    report = Report(trace, rows, {"metrics": summarize(rows), "backend": {"prefetch": stats}})
    (tmp_path / "raw").mkdir()
    with (tmp_path / "raw/hints.jsonl").open("w") as stream:
        for i, outcome in enumerate(("local_match", "local_match", "link_busy", "unavailable")):
            event = {
                "worker": "w1",
                "source_worker": "w0",
                "demand_id": i,
                "outcome": outcome,
                "candidates": [
                    {"worker": "w0", "waiting": 2, "missing": 0 if i == 0 else 1},
                    {
                        "worker": "w1",
                        "waiting": 0,
                        "missing": 16,
                        "available": 15 if i == 3 else 16,
                    },
                ],
            }
            print(json.dumps(event), file=stream)
    result = measure(report, tmp_path, control)
    assert result["needs_blocks"] == 4 and result["all_available"] == 3
    assert result["dispatched"] == result["local_matches"] == 2
    assert result["new_local_matches"] == result["longer_queue_matches"] == 1
    assert result["hint_delta_local_tokens"] == 256
    assert result["hint_delta_p95_us"] == 1000
    assert result["on_time"] == 3
    assert result["on_time_per_s"] == pytest.approx(result["requests_per_s"] * 0.75)
    assert result["tail_requests"] == 1
    assert result["tail_mean_scheduling_delay_us"] == 100_000
    assert result["tail_mean_after_scheduling_us"] == 51_000
