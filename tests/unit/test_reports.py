"""Reproduce reports from portable files without BLIS."""

import json
from dataclasses import replace

import pytest

from kvcue.contracts import Request, Result, Trace
from kvcue.experiments.metrics import prefix_stats, summarize
from kvcue.experiments.reporting import Report, compare
from kvcue.experiments.workload import save_trace
from kvcue.report import load_report


def example(*rows):
    trace = Trace(42, tuple(Request(r.arrival_us, 4, 16, 4, 2) for r in rows))
    summary = {
        "protocol": 1,
        "seed": trace.seed,
        "backend": {"name": "fixture", "workers": 2},
        "metrics": summarize(rows),
    }
    return Report(trace, list(rows), summary)


FIRST = Result(0, 0, "completed", "w0", 10, 0, 30, 20)
SECOND = replace(FIRST, request_id=1, arrival_us=40, worker="w1")


def test_hits_include_partial_local_and_external_reuse_once_per_request():
    second = replace(SECOND, local_tokens=4, external_tokens=8)
    third = replace(SECOND, request_id=2, arrival_us=80, external_tokens=16)
    report = example(FIRST, second, third)
    assert report.prefixes.hits == report.prefixes.repeat_hits == 2
    assert report.prefixes.candidates == 0
    text = report.render()
    assert "2/3 completed requests reused KV (66.67%)" in text
    assert "6.67%" in text and "40.00%" in text and "53.33%" in text


def test_possible_miss_requires_prior_completion_elsewhere_without_reuse():
    report = example(FIRST, SECOND)
    assert report.prefixes.example == (FIRST, SECOND)
    assert "Request 1 arrived later on w1 and reused no KV" in report.render()
    assert "cannot confirm" in report.render()
    for changed in (
        replace(FIRST, worker="w1"),
        replace(FIRST, e2e_us=41),
        replace(FIRST, status="dropped"),
    ):
        assert example(changed, SECOND).prefixes.candidates == 0
    for changes in ({"prefix_group": 9}, {"prefix_group": 9, "prefix_tokens": 0}):
        a, b = report.trace.requests
        trace = Trace(42, (a, replace(b, **changes)))
        assert prefix_stats(trace, report.rows).repeats == 0


def test_out_of_order_finishes_and_multiple_sources_count_each_miss_once():
    slow = replace(FIRST, e2e_us=100)
    fast = replace(FIRST, request_id=1, arrival_us=5)
    other = replace(SECOND, request_id=2, arrival_us=6)
    last = replace(SECOND, request_id=3, worker="w2")
    report = example(slow, fast, other, last)
    assert report.prefixes.candidates == 1
    assert report.prefixes.example == (fast, last)


def test_incomplete_requests_stay_out_of_latency_and_reuse_rates():
    failed = replace(FIRST, status="timed_out", worker=None, ttft_us=None, e2e_us=None)
    empty = example(failed)
    assert "No completed requests" in empty.render()
    assert "timed_out" in empty.render()
    mixed = example(failed, SECOND).render()
    assert "1/2 requests completed (50.00%)" in mixed
    assert "0/1 completed request reused KV (0.00%)" in mixed
    assert "rank 1 of 1" in mixed
    text = compare(empty, example(FIRST), "empty", "completed")
    assert "n/a" in text
    assert "Check outcomes" in text


def test_comparison_rejects_different_arrivals_even_with_the_same_seed():
    with pytest.raises(ValueError, match="different traces"):
        compare(example(FIRST), example(replace(FIRST, arrival_us=1)), "old", "new")


def test_comparison_changes_use_reference_then_comparison_and_percentage_points():
    ref = example(FIRST, SECOND)
    other = example(FIRST, replace(SECOND, local_tokens=16, ttft_us=20))
    text = compare(ref, other, "cold", "warm")
    assert "50.00%  +50.00 pp" in text
    assert "40.00%  +40.00 pp" in text
    assert "+0.010 ms" in text


def test_saved_run_is_validated_without_relying_on_generated_markdown(tmp_path):
    report = example(FIRST, SECOND)
    save_trace(report.trace, tmp_path / "trace.json")
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(report.summary))
    results = tmp_path / "results.jsonl"
    results.write_text("".join(json.dumps(vars(row)) + "\n" for row in report.rows))
    assert load_report(tmp_path).render() == report.render()
    assert not (tmp_path / "report.md").exists()
    summary.write_text(json.dumps({**report.summary, "seed": 7}))
    with pytest.raises(ValueError, match="does not match"):
        load_report(tmp_path)
    summary.write_text(json.dumps({**report.summary, "protocol": 99}))
    with pytest.raises(ValueError, match="protocol 1"):
        load_report(tmp_path)
    summary.write_text(json.dumps(report.summary))
    results.write_text(json.dumps(vars(FIRST)))
    with pytest.raises(ValueError, match="one record"):
        load_report(tmp_path)
