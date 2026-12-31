"""Exercise the CPU scheduler with constant, explicitly synthetic service times."""

import json

import pytest
import simulate_intent as sim


def costs():
    data = {"pressure": {"first": 90, "duration": 2150}}
    for role, duration in (("warm", 80), ("demand", 160)):
        for state in ("hit", "miss"):
            data[f"{role}-{state}"] = {"first": 75, "duration": duration}
    return data


@pytest.mark.parametrize("arm", sim.ARMS)
@pytest.mark.parametrize("scenario", sim.SCENARIOS)
def test_paired_schedule_and_eight_slot_queues(arm, scenario):
    run = sim.simulate(arm, scenario, 67, costs())
    fg = [r for r in run["rows"] if r["role"] == "demand"]
    warm = [r for r in run["rows"] if r["role"] == "warm"]
    assert sorted(r["index"] for r in fg) == list(range(96))
    assert sum(run["decisions"].values()) == (83 if arm in ("intent", "selective") else 0)
    assert len(warm) == run["metrics"]["warm"]
    for row in warm:
        assert row["index"] % 7 != 6 and row["output"] == 1
        assert row["at"] == 200 + row["index"] * 50
    for node in range(2):
        jobs = sorted(
            (r for r in run["rows"] if r["node"] == node), key=lambda r: (r["start"], r["at"])
        )
        assert [r["at"] for r in jobs] == sorted(r["at"] for r in jobs)
        for job in jobs:
            assert job["start"] >= job["at"]
            assert sum(r["start"] <= job["start"] < r["finish"] for r in jobs) <= 8
    if scenario == "both":
        assert min(r["start"] for r in fg) == 2150
    if arm == "locality-proxy":
        assert all(r["node"] == 0 and r["hit"] for r in fg)


def test_calibration_excludes_queue_and_unverified_prompts(tmp_path):
    trial = tmp_path / "pilot"
    trial.mkdir()
    row = dict(
        worker="A",
        submitted_ms=0,
        finished_ms=100,
        output_tokens=4,
        prompt_verified=True,
        cached_tokens=1024,
        ttft_ms=80,
        e2e_ms=100,
    )
    rows = [dict(row, submitted_ms=i) for i in range(8)]
    rows.extend(
        [dict(row, submitted_ms=8, ttft_ms=900), dict(row, worker="B", prompt_verified=False)]
    )
    (trial / "run.json").write_text(json.dumps(dict(demand=rows, pressure=[], hints=[])))
    assert sim.calibrate(tmp_path) == {"demand-hit": {"n": 8, "first": 80, "duration": 100}}
