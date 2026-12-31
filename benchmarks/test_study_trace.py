"""Use the full demand stream, but score only inherited long histories."""

import csv
from dataclasses import asdict

import fetch_qwen_trace as source
import pytest
from study_trace import LONG_HISTORY, paired, paired_csv, report
from trace_replay import POLICIES
from trace_workload import Options, Turn, history_size


def test_long_followup_without_a_hint_is_scored_even_when_other_traffic_evicts_it():
    turns = [Turn(i * 2000, -1, i, 7680, 1, ((i, 7680),)) for i in range(6)]
    # Every seventh request is held out. A large first prompt is never a follow-up.
    turns.append(Turn(12000, 0, 0, 7696, 1, ((0, 7680), (6, 16))))
    history = [history_size(turns, t) for t in turns]
    opt = Options(workers=1, capacity=7680, abandonment=0)
    trial = paired(turns, history, opt, POLICIES)
    for arm in trial["arms"].values():
        assert arm["cohorts"]["long"]["n"] == 1
        assert arm["cohorts"]["long_evicted"]["n"] == 1
    assert trial["arms"]["selective"]["cohorts"]["long"]["mean_pct"] == 0


def test_reports_use_only_paired_long_metrics_including_sensitivity():
    def arm(mean, delta):
        long = dict(n=3, mean=mean, p50=10, p95=30, p99=40, mean_pct=delta, p95_pct=0)
        return dict(mean=9999, mean_pct=9999, cohorts={"long": long})

    def trial(seed, baseline, warmed, delta):
        arms = {name: arm(baseline, 0) for name in POLICIES}
        arms["selective"] = arm(warmed, delta)
        return dict(settings=asdict(Options(seed=seed)), arms=arms)

    runs = [trial(1, 100, 90, -10), trial(2, 200, 150, -25)]
    data = dict(
        source=source.URL,
        sha256=source.SHA256,
        trace={"requests": source.ROWS},
        reference=runs,
        sensitivity={"workers=8": runs},
    )
    text = report(data)
    assert f"{LONG_HISTORY:,}" in text and "9999" not in text
    assert "| All long histories | 3 | 150.00 ms | 120.00 ms | -17.50%" in text
    assert "| workers=8 | -17.50% | +0.00% |" in text
    assert "Fully evicted subset" not in text
    records = list(csv.DictReader(paired_csv(data).splitlines()))
    assert [float(row["mean_change_pct"]) for row in records] == [-10, -25]
    runs[0]["arms"]["selective"]["cohorts"]["long"]["n"] = 2
    with pytest.raises(ValueError, match="matched"):
        paired_csv(data)
