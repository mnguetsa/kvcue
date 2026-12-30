"""Native BLIS gating, matched traffic and offline validation."""

import csv
import json
import subprocess
from xml.etree import ElementTree

import pytest

from kvcue.experiments.policy_report import summarize
from kvcue.experiments.policy_study import PolicyPlan, execute


def test_io_policy_study(tmp_path, monkeypatch):
    root = tmp_path / "policies"
    output = subprocess.check_output(
        [
            "make",
            "-s",
            "policy-study",
            f'ARGS=--requests 80 --jobs 2 --rate-mib-s 1 --burst-mib 1 --out "{root}"',
        ],
        text=True,
    )
    assert "17 cold BLIS replays" in output
    with (root / "results.csv").open(newline="") as src:
        rows = {r["arm"]: r for r in csv.DictReader(src)}
    assert len(rows) == 17
    assert len({(root / r["run"] / "raw/trace.csv").read_bytes() for r in rows.values()}) == 1
    assert all(int(r["completed"]) == 80 for r in rows.values())
    assert len(ElementTree.parse(root / "paired.svg").findall(".//{*}circle")) == 6
    # A one-MiB bucket cannot fund even one 2.5 MiB block.
    for source in ("client", "server"):
        assert int(rows[source]["bandwidth_skips"]) > 0
        assert int(rows[source]["speculative_bytes"]) == 0
        assert int(rows[source + "-open"]["speculative_bytes"]) > 0
        assert (root / rows[source]["run"] / "results.jsonl").read_bytes() == (
            root / rows["shared"]["run"] / "results.jsonl"
        ).read_bytes()
    assert int(rows["client-open"]["skipped_bytes"]) > 0
    assert int(rows["client-open"]["store_bytes"]) < int(rows["raw-client-open"]["store_bytes"])
    assert int(rows["shared"]["demand_read_bytes"]) > 0
    assert int(rows["shared-recompute"]["demand_read_bytes"]) == 0
    assert int(rows["shared-recompute"]["uncached_prompt_tokens"]) > int(
        rows["shared"]["uncached_prompt_tokens"]
    )
    with pytest.raises(FileExistsError):
        execute(root, PolicyPlan())
    monkeypatch.setenv("KVCUE_BLIS_POLICY", str(tmp_path / "absent"))
    report = (root / "report.md").read_text()
    assert summarize(root) == report
    path = root / rows["client"]["run"] / "raw/hints.jsonl"
    original = path.read_text()
    path.write_text(original.replace('"decision": "bandwidth"', '"decision": "transfer"', 1))
    with pytest.raises(ValueError, match="charge mismatch"):
        summarize(root)
    path.write_text(original)
    path = root / rows["shared"]["run"] / "raw/storage.jsonl"
    original = path.read_text()
    events = [json.loads(line) for line in original.splitlines()]
    next(e for e in events if e["op"] == "read")["request"] = "request_unknown"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="matching fetch decision"):
        summarize(root)
    path.write_text(original)
    path = root / rows["shared-adaptive"]["run"] / "raw/policy.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    next(e for e in events if e["op"] == "demand")["fetch_us"] += 1
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="invalid policy decision"):
        summarize(root)
    assert (root / "report.md").read_text() == report


def test_slow_device_declines_reads_during_inference(tmp_path):
    root = tmp_path / "slow"
    execute(
        root,
        PolicyPlan(
            tokens=1024,
            spacing=24,
            device="sata_ssd",
            demand_only=True,
            projected=True,
            requests=48,
        ),
        2,
    )
    assert "6 cold BLIS replays" in summarize(root)
    with (root / "results.csv").open(newline="") as src:
        rows = {r["arm"]: r for r in csv.DictReader(src)}
    assert int(rows["shared"]["demand_read_bytes"]) > 0
    assert int(rows["shared-adaptive"]["recompute_decisions"]) > 0
    assert int(rows["shared-adaptive"]["demand_read_bytes"]) == 0
    assert int(rows["shared"]["p95_us"]) > int(rows["shared-adaptive"]["p95_us"])
    row = rows["shared-projected"]
    assert int(row["recompute_decisions"]) > 0 and int(row["demand_read_bytes"]) == 0
    path = root / row["run"] / "raw/policy.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    decision = next(e for e in events if e["op"] == "demand")
    assert decision["projected_us"] > 0 and decision["queued_tokens"] >= 0
    decision["overlap_us"] += 1
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="invalid policy decision"):
        summarize(root)


def test_rejected_stores_are_not_duplicates(tmp_path):
    root = tmp_path / "small"
    execute(root, PolicyPlan(requests=12, shared_mib=1, demand_only=True), 2)
    summarize(root)
    with (root / "results.csv").open(newline="") as src:
        rows = {r["arm"]: r for r in csv.DictReader(src)}
    for arm in ("shared", "raw-shared"):
        row = rows[arm]
        assert int(row["store_bytes"]) == int(row["rejected_bytes"]) > 0
        assert int(row["duplicate_bytes"]) == int(row["published_bytes"]) == 0
