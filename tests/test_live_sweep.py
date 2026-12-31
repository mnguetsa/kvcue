"""Check the sweep driver without starting services or contacting a GPU."""

import json
import sys
import tomllib
from contextlib import contextmanager
from io import StringIO
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def sweep(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import live_sweep

    monkeypatch.setenv("LIVE_WORKER_PORT", "8000")
    monkeypatch.setenv("VLLM_API_KEY", "synthetic-worker-key")
    monkeypatch.setattr(Path, "is_socket", lambda self: True)
    return live_sweep


def test_services_per_length_and_exclusive_reports(sweep, tmp_path, monkeypatch):
    configs, closed = [], []

    def version(url, **options):
        assert url == "http://127.0.0.1:8000/version"
        assert options["headers"] == {"Authorization": "Bearer synthetic-worker-key"}
        assert options["trust_env"] is options["follow_redirects"] is False
        return httpx.Response(200, json={"version": "0.35.0", "ignored": "synthetic-worker-key"})

    monkeypatch.setattr(sweep.httpx, "get", version)

    @contextmanager
    def service(env, config):
        assert json.loads((tmp_path / "worker.json").read_text()) == {"version": "0.35.0"}
        port = str(9000 + len(configs))
        configs.append((env["KVCUE_APP_TOKEN"], tomllib.loads(config)))
        try:
            yield dict(env, LIVE_SERVICE_PORT=port)
        finally:
            closed.append(port)

    monkeypatch.setattr(sweep, "configured_service", service)
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/live_stream.py").write_text(
        """import json, os, sys
print(json.dumps(dict(port=os.environ["LIVE_SERVICE_PORT"])), file=sys.stderr)
print(json.dumps({"pass": True, "args": sys.argv[1:]}))
"""
    )
    args = ["--staging", "--out", str(tmp_path), "--socket", str(tmp_path / "a.sock")]
    assert sweep.main(args) == 0
    assert closed == ["9001", "9000", "9002", "9003"]
    assert configs[0][0] == configs[1][0] != configs[2][0]
    for i, (_, config) in enumerate(configs):
        worker = config["workers"]["default"]
        assert worker["kv_events_endpoint"] == f"ipc://{tmp_path}/a.sock"
        assert worker["kv_events_topic"] == "kv"
        assert config["residency"]["max_blocks_per_worker"] == 131072
        for key in ("min_history_tokens", "min_missing_tokens"):
            assert config["settings"].get(key) == (512 if i == 1 else None)
    for length, port in ((2048, "9000"), (4096, "9002"), (7680, "9003")):
        report = json.loads((tmp_path / f"{length}.json").read_text())
        extra = ["--tuned-port", "9001"] if length == 2048 else []
        assert report["args"] == ["--history-tokens", str(length), "--pairs", "100", *extra]
        assert json.loads((tmp_path / f"{length}.jsonl").read_text()) == {"port": port}
    with pytest.raises(SystemExit):
        sweep.main(args)
    assert len(configs) == 4


@pytest.mark.parametrize("length", ["512", "1024"])
def test_sweep_rejects_histories_outside_report(sweep, tmp_path, length, capsys):
    args = ["--staging", "--out", str(tmp_path), "--socket", str(tmp_path / "a.sock")]
    with pytest.raises(SystemExit, match="2"):
        sweep.main([*args, "--lengths", length])
    assert "invalid choice" in capsys.readouterr().err
    assert not (tmp_path / "worker.json").exists()


def test_existing_worker_evidence_is_never_replaced(sweep, tmp_path, monkeypatch):
    evidence = tmp_path / "worker.json"
    original = '{"version":"0.36.0"}\n'
    evidence.write_text(original)
    body = {"version": "0.36.0"}
    monkeypatch.setattr(sweep.httpx, "get", lambda *a, **kw: httpx.Response(200, json=body))
    assert sweep.record_worker(tmp_path) == "0.36.0"
    body["version"] = "0.35.0"
    with pytest.raises(ValueError, match="differs"):
        sweep.record_worker(tmp_path)
    assert evidence.read_text() == original


@pytest.mark.parametrize(
    "value", [None, 36, "0.35.0\n", "0.35.0/path", "0.35.0+synthetic-worker-key", "0.1." + "0" * 70]
)
def test_unsafe_worker_version(sweep, tmp_path, monkeypatch, value):
    reply = httpx.Response(200, json={"version": value})
    monkeypatch.setattr(sweep.httpx, "get", lambda *a, **kw: reply)
    with pytest.raises(ValueError, match="invalid worker version"):
        sweep.record_worker(tmp_path)
    assert not (tmp_path / "worker.json").exists()


@pytest.mark.parametrize("stream", ["stderr", "stdout"])
def test_worker_key_never_written(sweep, stream):
    report, progress = StringIO(), StringIO()
    env = {"KVCUE_APP_TOKEN": "sample-token", "VLLM_API_KEY": "synthetic-worker-key"}
    code = f'import sys; print(\'{{"error":"synthetic-worker-key"}}\', file=sys.{stream})'
    with pytest.raises(ValueError):
        sweep.measure([sys.executable, "-c", code], env, report, progress)
    assert not report.getvalue() and not progress.getvalue()
