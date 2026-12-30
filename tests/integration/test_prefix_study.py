"""Exercise long prefixes, signal controls and offline study validation in BLIS."""

import csv
import json
import subprocess
from pathlib import Path
from statistics import mean

import pytest

from kvcue.experiments.prefix_report import summarize
from kvcue.experiments.prefix_study import POLICIES, prefill_cost
from kvcue.report import load_report


def test_prefix_study_matched_demand_and_forecasts(tmp_path, monkeypatch):
    root = tmp_path / "long"
    original = Path("configs/blis/scenario.yaml").read_bytes()
    text = subprocess.check_output(
        [
            "make",
            "-s",
            "prefix-study",
            f'ARGS=--requests 48 --lengths 2048 --spacings 6 --jobs 2 --out "{root}"',
        ],
        text=True,
    )
    assert "6 replays" in text
    assert "Mean wait ms | Mean TTFT ms | p99 ms" in text
    assert "Write MiB | Published MiB" in text
    assert "Cross-client | Shorter queue" in text
    assert Path("configs/blis/scenario.yaml").read_bytes() == original
    assert b"max_model_len: 2304" in (root / "config/scenario.yaml").read_bytes()
    with (root / "results.csv").open(newline="") as stream:
        rows = {r["policy"]: r for r in csv.DictReader(stream)}
    assert set(rows) == set(POLICIES)
    reports = {k: load_report(root / r["run"]) for k, r in rows.items()}
    for k, r in rows.items():
        assert reports[k].trace.requests == reports["local"].trace.requests
        assert int(r["completed"]) == 48
        assert float(r["mean_wait_us"]) == mean(t.scheduling_delay_us for t in reports[k].rows)
        assert float(r["mean_ttft_us"]) == mean(t.ttft_us for t in reports[k].rows)
        assert int(r["published_bytes"]) == reports[k].shared.get("published_bytes", 0)
        assert 0 <= int(r["published_bytes"]) <= int(r["store_bytes"])
        assert int(r["vs_local_us"]) == int(r["p95_us"]) - int(rows["local"]["p95_us"])
    assert reports["direct"].prefetch["limits"]["prefix_tokens"] == 4096
    assert int(rows["direct"]["admitted"]) > 0
    assert reports["server"].trace.hints != reports["direct"].trace.hints
    assert "Server prediction" in reports["server"].render()
    assert int(rows["cost"]["recompute_us_per_block"]) == prefill_cost(root, 2048) > 0
    monkeypatch.setenv("KVCUE_BLIS_TRANSFER", str(tmp_path / "no-simulator"))
    report = (root / "report.md").read_text()
    assert summarize(root) == report
    path = root / rows["direct"]["run"] / "summary.json"
    changed = json.loads(path.read_text())
    changed["backend"]["prefetch"]["limits"]["prefix_tokens"] = 512
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="admission settings"):
        summarize(root)
    assert (root / "report.md").read_text() == report
