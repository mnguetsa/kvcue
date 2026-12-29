"""Run the pinned BLIS executable against real trace files on CPU."""

import json
import subprocess
import sys
from pathlib import Path

from kvcue.experiments.workload import generate, load_trace
from kvcue.report import load_report

ROOT = Path(__file__).resolve().parents[2]


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "kvcue.cli", *args], cwd=ROOT, text=True, capture_output=True
    )


def test_replay_preserves_routing_latency_and_cache_counts(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    generated = invoke("--requests", "100", "--out", first)
    assert generated.returncode == 0, generated.stderr
    assert load_trace(first / "trace.json") == generate(42, 100)
    replayed = invoke("--trace", first / "trace.json", "--out", second)
    assert replayed.returncode == 0, replayed.stderr
    for name in ("results.jsonl", "summary.json", "trace.json", "raw/trace.csv", "report.md"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    report = json.loads(generated.stdout)
    assert report["backend"]["name"] == "blis"
    assert report["backend"]["kv_blocks_per_worker"] > 0
    metrics = report["metrics"]
    assert metrics["completed"] == metrics["submitted"] == 100
    assert len(metrics["completed_by_worker"]) == 2
    assert metrics["reused_local_tokens"] > 0
    assert metrics["reused_external_tokens"] == 0
    assert (
        metrics["reused_local_tokens"] + metrics["uncached_prompt_tokens"]
        == metrics["prompt_tokens"]
    )
    assert (first / "raw" / "result.json").is_file()


def test_memory_budget_changes_capacity(tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    original = ROOT / "configs" / "blis"
    for filename in ["scenario.yaml", "load-only.yaml"]:
        text = (original / filename).read_text()
        (cfg / filename).write_text(text.replace("134217728", "67108864"))
    normal = invoke("--requests", "20")
    smaller = invoke("--requests", "20", "--config", cfg)
    assert normal.returncode == smaller.returncode == 0, normal.stderr + smaller.stderr
    assert (
        json.loads(smaller.stdout)["backend"]["kv_blocks_per_worker"]
        < json.loads(normal.stdout)["backend"]["kv_blocks_per_worker"]
    )


def test_missing_binary_is_actionable(tmp_path):
    response = invoke("--blis", tmp_path / "missing")
    assert response.returncode != 0
    assert "make setup-blis" in response.stderr


def test_make_prefetch_generates_and_replays_multiple_clients(tmp_path):
    a, b = tmp_path / "generate", tmp_path / "replay"
    text = subprocess.check_output(
        ["make", "-s", "prefetch", f'ARGS=--requests 50 --clients 4 --lead-ms 80 --out "{a}"'],
        cwd=ROOT,
        text=True,
    )
    assert "Client hints" in text
    assert load_report(a).prefetch["clients"] == 4
    replayed = invoke("--shared", "--prefetch", "--trace", a / "trace.json", "--out", b)
    assert replayed.returncode == 0, replayed.stderr
    assert load_report(a).rows == load_report(b).rows
    assert (a / "raw/hints.jsonl").read_bytes() == (b / "raw/hints.jsonl").read_bytes()


def test_make_report_and_json_for_the_same_ten_requests(tmp_path):
    target = tmp_path / "ten"

    def make(*args):
        return subprocess.check_output(["make", "-s", *args], cwd=ROOT, text=True)

    text = make("baseline", f'ARGS=--requests 10 --out "{target}"')
    assert text == (target / "report.md").read_text()
    assert text == make("report", f"RUN={target}", "KVCUE_BLIS=/missing")
    assert "10/10 requests completed" in text
    assert "3/10 completed requests reused KV (30.00%)" in text
    assert "768   26.14%" in text
    assert "56.869 ms" in text and "83.021 ms" in text
    assert "p95 and p99 both select the slowest request" in text
    assert "Requests in arrival order" in text
    data = make("baseline", "FORMAT=json", "ARGS=--requests 10")
    assert json.loads(data) == json.loads((target / "summary.json").read_text())
    compared = make("report", f"RUN={target}", f"COMPARE={target}")
    assert "Same trace" in compared and "+0.000 ms" in compared
