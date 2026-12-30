"""Exercise the study command, its controls and offline validation."""

import csv
import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import pytest

from kvcue.adapters.blis_storage import MIB
from kvcue.experiments.capacity import Plan, execute
from kvcue.experiments.capacity_report import summarize

ROOT = Path(__file__).resolve().parents[2]


def test_paired_study_and_offline_rebuild(tmp_path, monkeypatch):
    root = tmp_path / "study"
    output = subprocess.check_output(
        [
            "make",
            "-s",
            "capacity-study",
            f'ARGS=--requests 48 --capacities-mib 512 1024 --jobs 2 --out "{root}"',
        ],
        cwd=ROOT,
        text=True,
    )
    assert "15 cold replays" in output
    assert Plan.load(root) == Plan((42,), (512, 1024), 48)
    with (root / "results.csv").open(newline="") as stream:
        cases = list(csv.DictReader(stream))
    assert len(cases) == 15
    assert len({(root / r["run"] / "trace.json").read_bytes() for r in cases}) == 1
    assert len(ElementTree.parse(root / "paired.svg").findall(".//{*}circle")) == 4
    lookup = {(r["shared_mib"], r["variant"]): r for r in cases}
    for r in cases:
        assert int(r["completed"]) == 48
        assert int(r["peak_bytes"]) <= int(r["shared_mib"]) * MIB
        if r["control"]:
            off = lookup[r["shared_mib"], r["control"]]
            assert int(r["hint_delta_p95_us"]) == int(r["p95_us"]) - int(off["p95_us"])
        else:
            assert not r["hint_delta_p95_us"]
        if r["variant"] in {"D2", "D3"}:
            events = (root / r["run"] / "raw/hints.jsonl").read_text().splitlines()
            matches = [e for line in events if (e := json.loads(line))["outcome"] == "local_match"]
            assert int(r["cross_client_matches"]) == sum(
                e["cross_client_bytes"] > 0 for e in matches
            )

    with pytest.raises(FileExistsError):
        execute(root, Plan())
    monkeypatch.setenv("KVCUE_BLIS_TRANSFER", str(tmp_path / "missing"))
    saved = [
        (root / f, (root / f).read_bytes()) for f in ("report.md", "paired.svg", "results.csv")
    ]
    summarize(root)
    assert all(f.read_bytes() == data for f, data in saved)

    # A portable trace alone cannot detect accidental changes to native input.
    path = root / "seed-42/512MiB/D1/raw/trace.csv"
    path.write_text(path.read_text().replace("client-0", "client-x", 1))
    with pytest.raises(ValueError, match="changed the trace"):
        summarize(root)
    assert all(f.read_bytes() == data for f, data in saved)
