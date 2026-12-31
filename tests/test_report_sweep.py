"""Check the same matched control is used for admission and tuning in public results."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def reporter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import report_sweep

    return report_sweep


def make_report(folder, length):
    trials = []
    short = length < 4096
    for i in range(1, 101):
        for label in ("tuned", "no_hint", "default") if short else ("no_hint", "default"):
            hint = label != "no_hint"
            warm = label == "tuned" or hint and not short
            row = {
                "pair": i,
                "hint": hint,
                "short_first": i % 2 == 0,
                "admission": "queued" if warm else "short_history" if hint else None,
                "target": dict(
                    ttft_ms=70 if warm else 100 + int(hint), cached_tokens=length if warm else 0
                ),
                "companion": dict(ttft_ms=55, cached_tokens=0),
                "computed": length + 514 + int(warm),
                "counters": dict(
                    hints=int(hint),
                    short_history=int(hint and short and not warm),
                    queued=int(warm),
                    dispatched=int(warm),
                    completed=int(warm),
                    residency_estimates=int(warm),
                    heuristic_checks=0,
                ),
            }
            if short:
                row["condition"] = label
            trials.append(row)
    data = {"trials": trials, "history_tokens": length, "pass": True, "lead_ms": 1000, "seed": 42}
    (folder / f"{length}.json").write_text(json.dumps(data))


def test_table_shows_actual_default_control_and_tuned_gain(reporter, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(reporter, "HISTORIES", (512, 4096))
    a, b = tmp_path / "v35", tmp_path / "v36"
    for path, version in ((a, "0.35.0"), (b, "0.36.0")):
        path.mkdir()
        (path / "worker.json").write_text(json.dumps({"version": version}))
        make_report(path, 512)
        make_report(path, 4096)
    rows = reporter.collect(a, b)
    table, intervals = reporter.tables(rows)
    assert len(rows) == 400
    assert "| 512 | 0.35 | 100.0 ms | 101.0 ms | 70.0 ms | **30.0%** |" in table
    assert "| 4,096 | 0.36 | 100.0 ms | 70.0 ms | — | **30.0%** |" in table
    assert rows[0]["default_cached_tokens"] == 0
    assert rows[0]["tuned_cached_tokens"] == 512
    assert rows[-1]["tuned_cached_tokens"] == ""
    assert "30.0% to 30.0% | 100 | 100.0 → 70.0" in intervals
    result = tmp_path / "out.csv"
    args = ["--v35", str(a), "--v36", str(b), "--csv", str(result), "--details"]
    reporter.main(args)
    original = capsys.readouterr().out
    reporter.main(["--from-csv", str(result), "--details"])
    assert capsys.readouterr().out == original == table + "\n\n" + intervals + "\n"
    with pytest.raises(FileExistsError):
        reporter.main(args)
    with pytest.raises(ValueError, match="distinct worker"):
        reporter.collect(a, a)
    with pytest.raises(ValueError, match="expected a vLLM"):
        reporter.collect(b, a)


def test_cannot_recompute_from_partial_or_mislabeled_data(reporter, tmp_path):
    make_report(tmp_path, 512)
    rows = reporter.load_result(tmp_path, "0.35", 512)
    with pytest.raises(ValueError, match="100 matched"):
        reporter.observations(rows[:-1], 512)
    rows[0]["default_cached_tokens"] = 512
    with pytest.raises(ValueError, match="unexpected history reuse"):
        reporter.observations(rows, 512)


def test_wrong_length_rejected(reporter, tmp_path):
    make_report(tmp_path, 512)
    (tmp_path / "512.json").rename(tmp_path / "1024.json")
    with pytest.raises(ValueError, match="unexpected trial setup"):
        reporter.load_result(tmp_path, "0.35", 1024)


def test_published_tables_match_paired_timings(reporter, capsys):
    root = Path(__file__).parents[1]
    csv_path = root / "benchmarks/data/a100-stream.csv"
    reporter.main(["--from-csv", str(csv_path), "--details"])
    means, intervals = capsys.readouterr().out.strip().split("\n\n")
    guide = (root / "docs/benchmarking.md").read_text(encoding="utf-8")
    assert means in (root / "README.md").read_text(encoding="utf-8")
    assert means in guide
    assert intervals in guide
