"""Run the installed kvcue[server] against a fake vLLM over loopback HTTP."""

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from contextlib import closing
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

HOST = "127.0.0.1"
TOKENS = [42] * 4096


class Worker(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body=b"", media="text/plain"):
        self.send_response(200)
        self.send_header("Content-Type", media)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply()
        elif self.path == "/metrics":
            self.reply(b"vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/completions" or self.headers.get("Authorization") != self.server.auth:
            return self.send_error(403)
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(data)
        size = len(data["prompt"])
        result = {
            "choices": [{"index": 0, "finish_reason": "length"}],
            "usage": {"prompt_tokens": size, "completion_tokens": 1, "total_tokens": size + 1},
        }
        self.reply(json.dumps(result).encode(), "application/json")


def exercise(service, port, key, worker, metrics_key):
    def request(path, data=None, *, token=key, status=200):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        body = None
        if data is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(data)
        with closing(HTTPConnection(HOST, port, timeout=2)) as conn:
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            if response.status != status:
                raise RuntimeError(f"{path} returned HTTP {response.status}")
            if response.headers.get_content_type() == "text/plain":
                return response.read().decode()
            return json.load(response)

    deadline = time.monotonic() + 10
    while service.poll() is None and time.monotonic() < deadline:
        try:
            if request("/readyz", token=None) == "ok":
                break
        except ConnectionRefusedError:
            pass
        time.sleep(0.05)
    else:
        raise RuntimeError("Service did not start. Check the installed kvcue[server] package.")

    request("/v1/metrics", token=None, status=401)
    request("/v1/metrics", token=metrics_key, status=401)
    request("/metrics", status=401)
    prefix = request("/v1/prefixes", {"token_ids": TOKENS}, status=201)
    hint = {"handle": prefix["handle"], "cached_tokens": 0, "event": "focus"}
    if request("/v1/hints", hint) != {"decision": "queued"}:
        raise RuntimeError("Expected the configured focus event to be admitted")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        metrics = request("/v1/metrics")
        if metrics["inflight"] == 0:
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("Warm-up did not finish in time")
    if metrics.get("completed") != 1 or len(worker.calls) != 1:
        raise RuntimeError("Expected exactly one completed warm-up")
    call = worker.calls[0]
    if not prefix["cache_salt"] or call["cache_salt"] != prefix["cache_salt"]:
        raise RuntimeError("Warm-up used the wrong cache salt")
    if call["prompt"] != [*TOKENS, 0] or call["max_tokens"] != 1:
        raise RuntimeError("Warm-up did not match the registered prefix")
    samples = request("/metrics", token=metrics_key).splitlines()
    labels = ('mode="smart",decision="completed"', 'decision="completed",mode="smart"')
    if not any(f"kvcue_decisions_total{{{fields}}} 1" in samples for fields in labels):
        raise RuntimeError("Prometheus did not report the completed warm-up")


def main():
    key, upstream = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    metrics_key = secrets.token_urlsafe(32)
    with TemporaryDirectory() as tmp, ThreadingHTTPServer((HOST, 0), Worker) as worker:
        worker.auth = f"Bearer {upstream}"
        worker.calls = []
        config = Path(tmp) / "smoke.toml"
        config.write_text(
            '[settings]\nmode = "smart"\nallowed_hints = ["focus"]\n'
            '[observability]\ndecision_log = "json"\nmetrics_token_env = "SMOKE_METRICS_KEY"\n'
            '[tenants]\nsmoke = "SMOKE_KEY"\n'
            f'[workers.default]\nbase_url = "http://{HOST}:{worker.server_port}"\n'
            'model = "smoke"\napi_key_env = "SMOKE_WORKER_KEY"\n',
            encoding="utf-8",
        )
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
        args = [sys.executable, "-m", "kvcue", "serve", "--config", config.name]
        args += ["--host", HOST, "--port", str(port)]
        env = dict(
            os.environ, SMOKE_KEY=key, SMOKE_WORKER_KEY=upstream, SMOKE_METRICS_KEY=metrics_key
        )
        env.pop("PYTHONPATH", None)
        thread = Thread(target=worker.serve_forever)
        thread.start()
        try:
            with subprocess.Popen(
                args, cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            ) as service:
                try:
                    exercise(service, port, key, worker, metrics_key)
                finally:
                    service.terminate()
                    try:
                        output, _ = service.communicate(timeout=12)
                    except subprocess.TimeoutExpired:
                        service.kill()
                        raise
                if service.returncode not in (0, -signal.SIGTERM):
                    raise RuntimeError("Service shut down unexpectedly")
                lines = output.splitlines()
                expected = dict(
                    mode="smart", event="focus", tokens=len(TOKENS), decision="completed"
                )
                if len(lines) != 1 or not expected.items() <= json.loads(lines[0]).items():
                    raise RuntimeError("Expected one completed decision in the JSON log")
        finally:
            worker.shutdown()
            thread.join()
    print("PASS — verified smart warm-up, cache salt, JSON log and authenticated Prometheus scrape")


if __name__ == "__main__":
    main()
