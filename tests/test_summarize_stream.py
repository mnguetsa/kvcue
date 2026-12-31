"""Offline checks for paired analysis of the live streaming reports."""

import json
import runpy
from pathlib import Path

import pytest

tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/summarize_stream.py"))
summarize = tool["summarize"]


def fixture(n):
    rows = []
    for i in range(1, n + 1):
        for hint in (i % 2 == 0, i % 2 != 0):
            rows.append(
                dict(
                    pair=i,
                    hint=hint,
                    target=dict(ttft_ms=i if hint else i * 2, cached_tokens=7680 if hint else 0),
                    companion=dict(ttft_ms=10, cached_tokens=0),
                )
            )
    return {"pass": True, "trials": rows}


def test_full_report_and_nearest_ranks(tmp_path, capsys):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(fixture(100)))
    tool["main"]([str(path), "--expect-pairs", "100"])
    report = json.loads(capsys.readouterr().out)
    assert (report["pairs"], report["trials"]) == (100, 200)
    target = report["target"]
    assert target["no_hint"] == dict(
        mean_ms=101, p50_ms=100, p95_ms=190, p99_ms=198, hits=0, cached_tokens_total=0
    )
    assert target["typing"]["hits"] == target["paired_wins"] == 100
    assert target["reduction_pct"] == 50
    assert target["reduction_ci95_pct"] == [50, 50]
    assert report["companion"]["ties"] == 100
    assert report["companion"]["paired_wins"] == 0


def test_misses_and_slowdowns_remain_in_ratio_of_means():
    data = fixture(4)
    for row in data["trials"]:
        if row["hint"] and row["pair"] == 1:
            row["target"].update(cached_tokens=0, ttft_ms=21)
            row["admission"] = "busy"
    result = summarize(data)["target"]
    assert result["typing"]["hits"] == result["paired_wins"] == 3
    assert result["reduction_pct"] == -50
    assert result["reduction_ci95_pct"] is None


def test_bootstrap_groups_by_adjacent_pair_ids():
    data = fixture(8)
    for row in data["trials"]:
        row["target"]["ttft_ms"] = 10
        if row["hint"]:
            row["target"]["ttft_ms"] = 5 if row["pair"] <= 4 else 20
    # Sampling the first or second four-pair block twice gives the two extremes.
    expected = summarize(data)
    assert expected["target"]["reduction_ci95_pct"] == [-100, 50]
    data["trials"].sort(key=lambda row: (row["hint"], row["pair"] % 4))
    assert summarize(data) == expected


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update({"pass": False}),
        lambda d: d.update(pairs=100),
        lambda d: d["trials"].pop(),
        lambda d: d["trials"][0].update(pair=0),
        lambda d: d["trials"][0].update(pair=5),
        lambda d: d["trials"][0].update(pair=True),
        lambda d: d["trials"][0].update(hint=0),
        lambda d: d["trials"][0].update(hint=True),
        lambda d: d["trials"][0]["target"].update(ttft_ms=float("nan")),
        lambda d: d["trials"][0]["target"].update(ttft_ms=0),
        lambda d: d["trials"][0]["target"].update(cached_tokens=9000),
        lambda d: d["trials"][0]["companion"].update(cached_tokens=-1),
        lambda d: d["trials"][0]["companion"].update(cached_tokens=False),
    ],
)
def test_reject_invalid_trials(change):
    data = fixture(4)
    change(data)
    with pytest.raises(ValueError):
        summarize(data)


def test_cli_refuses_truncated_run(tmp_path, capsys):
    path = tmp_path / "partial.json"
    path.write_text(json.dumps(fixture(4)))
    with pytest.raises(SystemExit, match="2"):
        tool["main"]([str(path), "--expect-pairs", "100"])
    assert not capsys.readouterr().out


def triplets(n):
    rows = []
    for i in range(1, n + 1):
        for condition, ms in (("no_hint", i * 2), ("default", i * 3), ("tuned", i)):
            rows.append(
                dict(
                    pair=i,
                    condition=condition,
                    hint=condition != "no_hint",
                    target=dict(ttft_ms=ms, cached_tokens=2048 if condition == "tuned" else 0),
                    companion=dict(ttft_ms=10 + ms, cached_tokens=0),
                )
            )
    return {"pass": True, "pairs": n, "history_tokens": 2048, "trials": rows}


def test_triplets_share_baseline_and_match_paired_analysis(tmp_path, capsys):
    data = triplets(100)
    data["trials"].sort(key=lambda row: (row["condition"], row["pair"] % 4))
    path = tmp_path / "short.json"
    path.write_text(json.dumps(data))
    tool["main"]([str(path), "--expect-pairs", "100"])
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"default", "tuned"}
    for condition, summary in result.items():
        subset = [
            {k: v for k, v in row.items() if k != "condition"}
            for row in data["trials"]
            if row["condition"] in ("no_hint", condition)
        ]
        assert summary == summarize({**data, "trials": subset})
        assert (summary["pairs"], summary["trials"]) == (100, 200)
    for role in ("target", "companion"):
        assert result["default"][role]["no_hint"] == result["tuned"][role]["no_hint"]
    default = result["default"]["target"]
    tuned = result["tuned"]["target"]
    assert default["typing"]["hits"] == default["paired_wins"] == 0
    assert tuned["typing"]["hits"] == tuned["paired_wins"] == 100
    assert default["reduction_ci95_pct"] == [-50, -50]
    assert tuned["reduction_ci95_pct"] == [50, 50]


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["trials"].pop(0),
        lambda d: d["trials"][0].update(pair=2),
        lambda d: d["trials"][0].update(hint=True),
        lambda d: d["trials"][1].update(hint=False),
        lambda d: d["trials"][2].update(hint=False),
        lambda d: d["trials"][1].update(condition="tuned"),
        lambda d: d["trials"][2].update(condition="other"),
        lambda d: d["trials"][1].pop("condition"),
    ],
)
def test_reject_unmatched_triplets(change):
    data = triplets(4)
    change(data)
    with pytest.raises(ValueError):
        summarize(data)
