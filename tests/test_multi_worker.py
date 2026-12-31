"""Check worker selection in the offline demo and the read-only staging probe."""

import asyncio
import runpy
from pathlib import Path

import httpx

run = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/multi_worker.py"))["run"]


def test_busy_target_does_not_send_a_second_warmup_to_idle_worker(capsys):
    asyncio.run(run(live_shadow=False))
    assert capsys.readouterr().out.splitlines() == [
        "worker=worker_a admission=queued outcome=completed",
        "worker=worker_b admission=queued outcome=completed",
        "worker=worker_a admission=queued outcome=busy",
        "warmups worker_a=1 worker_b=1",
    ]


def test_live_shadow_only_reads_metrics_with_each_workers_credential(monkeypatch, capsys):
    monkeypatch.setenv("VLLM_MODEL", "test-model")
    for name in ("A", "B"):
        monkeypatch.setenv(f"VLLM_{name}_URL", f"https://{name.lower()}.test")
        monkeypatch.setenv(f"VLLM_{name}_API_KEY", f"key-{name}")
    calls = []

    def respond(request):
        calls.append((request.method, str(request.url), request.headers["authorization"]))
        busy = int(request.url.host == "b.test")
        return httpx.Response(
            200, text=f"vllm:num_requests_running {busy}\nvllm:num_requests_waiting 0\n"
        )

    asyncio.run(run(live_shadow=True, transport=httpx.MockTransport(respond)))
    assert calls == [
        ("GET", "https://a.test/metrics", "Bearer key-A"),
        ("GET", "https://b.test/metrics", "Bearer key-B"),
    ]
    assert capsys.readouterr().out.splitlines() == [
        "worker=worker_a admission=queued outcome=would_warm",
        "worker=worker_b admission=queued outcome=busy",
    ]
