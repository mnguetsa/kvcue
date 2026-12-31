"""Check matched open-loop load and native BLIS session affinity."""

import csv
import json
from collections import Counter
from dataclasses import replace

import pytest

from kvcue.experiments.load_report import aggregate, compare_pair
from kvcue.experiments.local_load import LEAD_US, PRESSURE, backend, workload
from kvcue.experiments.runner import run


@pytest.mark.parametrize("burst", [False, True])
def test_placement_changes_only_background_clients(burst):
    balanced = workload(42, 100, 125_000, "balanced", burst)
    uneven = workload(42, 100, 125_000, "uneven", burst)
    assert balanced.requests[:2] == uneven.requests[:2]
    assert tuple(r.client_id for r in balanced.requests[:2]) == PRESSURE
    assert balanced.hints == uneven.hints
    assert balanced.public_prefixes == uneven.public_prefixes
    foreground = []
    background = []
    for i, (a, b) in enumerate(zip(balanced.requests, uneven.requests, strict=True)):
        if a.client_id not in PRESSURE:
            assert a == b
            foreground.append(i)
        elif i >= 2:
            assert b == replace(a, client_id=PRESSURE[0])
            background.append(a.client_id)
    assert background == list(PRESSURE) * 25
    assert len(foreground) == 100
    reserved = set(foreground[6::7])
    assert balanced.hints
    for hint in balanced.hints:
        assert hint.request_id in foreground and hint.request_id not in reserved
        request = balanced.requests[hint.request_id]
        source = balanced.requests[hint.source_id]
        assert source.client_id not in PRESSURE
        assert source.arrival_us < hint.arrival_us == request.arrival_us - LEAD_US
        assert balanced.prefix_label(source) == balanced.prefix_label(request)


@pytest.mark.parametrize("shape", ["balanced", "uneven"])
def test_only_background_has_session_affinity_to_primed_workers(tmp_path, shape):
    trace = workload(42, 100, 125_000, shape)
    out = tmp_path / shape
    summary = run(trace, backend(hints=True), out)
    assert summary["metrics"]["completed"] == len(trace.requests)
    assert summary["metrics"]["reused_external_tokens"] == 0
    dispatched = summary["backend"]["prefetch"]["dispatched"]
    assert dispatched > 0
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    owners = {client: rows[i]["worker"] for i, client in enumerate(PRESSURE)}
    assert len(set(owners.values())) == 2

    rounds = Counter()
    warmups = 0
    with (out / "raw/trace.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            i = int(record["request_id"])
            if i < len(trace.requests) and trace.requests[i].client_id in PRESSURE:
                client = trace.requests[i].client_id
                assert record["session_id"] == client
                assert int(record["round_index"]) == rounds[client]
                rounds[client] += 1
                assert rows[i]["worker"] == owners[client]
                assert rows[i]["local_tokens"] == 0
            else:
                assert record["session_id"] == "" and record["round_index"] == "0"
                if i >= len(trace.requests):
                    warmups += 1
    assert warmups == dispatched
    # Counts include each session's primer.
    expected = (26, 26) if shape == "balanced" else (51, 1)
    assert tuple(rounds[c] for c in PRESSURE) == expected


def test_paired_report_separates_pressure_and_checks_raw_evidence(tmp_path):
    trace = workload(42, 100, 280_000, "uneven")
    for label in ("off", "on"):
        run(trace, backend(label == "on"), tmp_path / label)
    pair = compare_pair(tmp_path, trace, "cache-aware")
    assert pair["off"]["pressure_a"] == pair["on"]["pressure"] == 50
    assert pair["off"]["foreground"] == pair["on"]["foreground"] == 100
    assert pair["off"]["sent"] == 0 < pair["on"]["sent"]
    for label in ("off", "on"):
        native = json.loads((tmp_path / label / "raw/result.json").read_text())
        times = {
            int(r["id"].removeprefix("request_")): r["ttft_us"]
            for r in native["request_rows"]
            if r["fate"] == "completed"
        }
        fg = [times[i] for i, r in enumerate(trace.requests) if r.client_id not in PRESSURE]
        assert pair[label]["p95"] == sorted(fg)[94] / 1000
        assert pair[label]["held_out_p95"] == sorted(fg[6::7])[-1] / 1000
    summary = aggregate([pair])
    assert summary["delta"] == summary["high"] == summary["low"]
    path = tmp_path / "on/raw/result.json"
    native["request_rows"][0]["ttft_us"] += 1
    path.write_text(json.dumps(native))
    with pytest.raises(ValueError, match="differs from BLIS"):
        compare_pair(tmp_path, trace, "cache-aware")
