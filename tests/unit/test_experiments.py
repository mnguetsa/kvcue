"""Contract tests run without any external simulator."""

import csv
from dataclasses import replace

import pytest

from kvcue.adapters.blis import encode_trace
from kvcue.contracts import Measurement, Request, Result, Trace
from kvcue.experiments.metrics import summarize
from kvcue.experiments.runner import run, validate
from kvcue.experiments.workload import generate, load_trace


class FixedLatency:
    def run(self, trace, directory):
        rows = [
            Result(i, req.arrival_us, "completed", "w0", 10, 0, 20, req.prompt_tokens)
            for i, req in enumerate(trace.requests)
        ]
        return Measurement(rows, {"name": "fixture"})


def test_replace_backend_and_save_trace(tmp_path):
    trace = generate(0, 20)
    report = run(trace, FixedLatency(), tmp_path / "run")
    assert report["metrics"]["ttft_us"] == {"p50": 10, "p95": 10, "p99": 10}
    assert load_trace(tmp_path / "run" / "trace.json") == trace
    with pytest.raises(FileExistsError):
        run(trace, FixedLatency(), tmp_path / "run")


def test_trace_seed_and_order():
    trace = generate(42, 1000)
    assert trace == generate(42, 1000)
    assert trace != generate(43, 1000)
    assert all(
        r.arrival_us < s.arrival_us
        for r, s in zip(trace.requests, trace.requests[1:], strict=False)
    )
    with pytest.raises(ValueError, match="out of order"):
        Trace(42, tuple(reversed(trace.requests)))


def test_trace_validation():
    with pytest.raises(ValueError, match="empty"):
        Trace(1, ())
    with pytest.raises(ValueError, match="positive"):
        generate(1, 0)
    req = Request(0, 3, 32, 4, 8)
    with pytest.raises(ValueError, match="consistent"):
        Trace(1, (req, replace(req, prefix_tokens=64)))


def test_trace_v4_encodes_only_the_suffix_in_input_tokens(tmp_path):
    encode_trace(Trace(42, (Request(1, 5, 256, 17, 4),)), tmp_path)
    with (tmp_path / "trace.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert (row["prefix_group"], row["prefix_length"], row["input_tokens"]) == ("p5", "256", "17")
    assert row["arrival_time_us"] == "1"
    assert "trace_version: 4" in (tmp_path / "trace.yaml").read_text()


@pytest.mark.parametrize(
    "change",
    [
        {"request_id": 2},
        {"arrival_us": -1},
        {"ttft_us": None},
        {"e2e_us": 1},
        {"worker": None},
        {"prompt_tokens": 0},
        {"external_tokens": 1000},
        {"local_tokens": -1},
    ],
)
def test_bad_backend_measurements_fail(change, tmp_path):
    trace = generate(42, 1)
    row = FixedLatency().run(trace, tmp_path).rows[0]
    with pytest.raises(ValueError):
        validate(trace, [replace(row, **change)])


def test_missing_records_cannot_silently_change_percentiles():
    with pytest.raises(ValueError, match="one record"):
        validate(generate(42, 1), [])


def test_failures_separate_from_latency_and_token_counts():
    dropped = Result(100, 0, "dropped", None, None, None, None, 10)
    assert summarize([dropped])["ttft_us"]["p99"] is None
    rows = [Result(i, 0, "completed", "w0", i + 1, 0, 200, 10, 4, 2) for i in range(100)]
    metrics = summarize([*rows, dropped])
    assert metrics["submitted"] == 101
    assert metrics["outcomes"] == {"completed": 100, "dropped": 1}
    assert metrics["uncached_prompt_tokens"] == 400
    assert metrics["ttft_us"] == {"p50": 50, "p95": 95, "p99": 99}
