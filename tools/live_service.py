"""Probe the installed kvcue[server] CLI and HTTP service on a dedicated staging host.

Run with VLLM_API_KEY set and two idle Qwen/Qwen3-0.6B workers on loopback
ports 8000 and 8001. Enable prefix caching, prompt token details and 16-token
blocks. Uses synthetic IDs, never resets worker caches, and emits one JSON report.
"""

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import tomllib
import traceback
from collections import Counter
from contextlib import contextmanager
from http import HTTPStatus
from importlib.metadata import version
from pathlib import Path
from socketserver import BaseRequestHandler, TCPServer
from tempfile import TemporaryDirectory
from threading import Thread

import httpx

HOST = "127.0.0.1"
MODEL = "Qwen/Qwen3-0.6B"
PORT = int(os.getenv("LIVE_WORKER_PORT", "8000"))
WORKERS = {"default": PORT, "worker_b": PORT + 1}
COMMAND = [sys.executable, "-m", "kvcue"]
IDS = list(range(1000, 5096))
BLOCK = IDS[:16]
POST = ("prefixes", "hints", "placement", "cancel", "forget")
ROLES = ("LIVE_A", "LIVE_B", "LIVE_SCRAPE")
DECISIONS = """
off ignored_event unknown short_history unknown_residency resident_or_short too_late
duplicate capacity rate_limited busy too_late_after_check would_warm completed cancelled
timeout backend_error
""".split()


class Failure(Exception):
    """Only raise with fixed labels, numeric counts or known decision names."""


def require(condition, label):
    if not condition:
        raise Failure(label)


def origin(port):
    return f"http://{HOST}:{port}"


def config(mode="smart", style="json", *, scrape=True, workers=WORKERS, model=MODEL, **options):
    settings = dict(mode=mode, heuristic_enabled=False, allowed_hints=["typing", "focus"])
    settings.update(options)
    lines = ["[settings]", *(f"{k} = {json.dumps(v)}" for k, v in settings.items())]
    lines += ["[observability]", f'decision_log = "{style}"']
    if scrape:
        lines.append('metrics_token_env = "LIVE_SCRAPE"')
    lines += ["[tenants]", 'alpha = "LIVE_A"', 'beta = "LIVE_B"']
    for name, port in workers.items():
        lines += [
            f"[workers.{name}]",
            f'base_url = "{origin(port)}"',
            f'model = "{model}"',
            'api_key_env = "VLLM_API_KEY"',
        ]
    return "\n".join(lines)


def cli(path, env, *args, error=None):
    run = subprocess.run(
        [*COMMAND, *args], cwd=path.parent, env=env, capture_output=True, text=True, timeout=20
    )
    require(run.returncode == (2 if error else 0), f"CLI {args[0]} exit {run.returncode}")
    if error:
        require(error in run.stderr, f"CLI missing diagnostic for {args[0]}")
    for key in (*ROLES, "VLLM_API_KEY"):
        require(env[key] not in run.stdout + run.stderr, "CLI credential disclosure")
    return run.stdout.strip()


def check_cli(path, env, report):
    def run(*args, **kwargs):
        return cli(path, env, *args, **kwargs)

    installed = version("kvcue")
    require(run("--version") == f"kvcue {installed}", "version")
    report["version"] = installed
    for cmd in ([], ["init"], ["demo"], ["check"], ["serve"]):
        require("usage:" in run(*cmd, "--help"), "CLI help")
    for mode in ("off", "shadow", "smart", "active"):
        demo = json.loads(run("demo", "--mode", mode))
        final = {"off": "off", "shadow": "would_warm"}.get(mode, "completed")
        require(demo["mode"] == mode and demo["metrics"][final] == 1, f"demo {mode}")
        require(demo["reused_tokens"] == (7680 if final == "completed" else 0), "demo reuse")
    run("init")
    template = path.read_text()
    require(tomllib.loads(template)["settings"]["mode"] == "shadow", "template")
    run("init", error="already exists")
    require(path.read_text() == template, "init overwrote configuration")
    run("init", "--config", "another.toml")
    require((path.parent / "another.toml").read_text() == template, "custom init path")
    for data, error in (
        ("[settings", "valid TOML"),
        (config() + "\n[bogus]", "unknown configuration table"),
        (config("invalid"), "mode must be"),
        (config(style="bad"), "decision_log"),
        (config(max_tenants=1), "tenant limit"),
        (config(timeout_seconds=61), "timeout_seconds"),
        (config().replace("LIVE_A", "LIVE_MISSING"), "unset"),
        (config().replace("LIVE_A", "LIVE_B"), "distinct tenant credentials"),
        (config().replace("LIVE_SCRAPE", "LIVE_A"), "separate credential"),
        (config().replace("VLLM_API_KEY", "LIVE_A"), "separate credential"),
    ):
        path.write_text(data)
        run("check", "--config", path.name, error=error)
    path.write_text(config(model="wrong-alias"))
    run("check", "--cache-metrics", error="model_name")
    path.write_text(config(block_size=32))
    run("check", "--cache-metrics", error="block_size mismatch")
    path.write_text(config())
    require("Cache metrics available" in run("check", "--cache-metrics"), "cache metrics")
    run("serve", "--port", "0", error="port must be")
    report["commands"] = [
        "help",
        "version",
        "demo (all modes)",
        "init",
        "invalid configurations",
        "check --cache-metrics (valid, wrong model, wrong block size)",
    ]


class API:
    def __init__(self, client, env, report):
        self.client, self.env, self.report = client, env, report
        self.records = []
        self.private = [env[key] for key in (*ROLES, "VLLM_API_KEY")]
        self.private.extend(["untrusted_event", "alpha", "beta", "worker_b"])
        self.sizes = {}

    def request(self, route, data=None, *, status=200, role="LIVE_A", **kwargs):
        path = {"readyz": "/readyz", "healthz": "/healthz", "scrape": "/metrics"}.get(
            route, "/v1/" + route
        )
        method = kwargs.pop("method", "POST" if route in POST else "GET")
        headers = [("Authorization", "Bearer " + self.env[role])] if role else []
        headers.extend(kwargs.pop("extra", []))
        response = self.client.request(method, path, headers=headers, json=data, **kwargs)
        actual = response.status_code
        require(actual == status, f"{route} expected {status}, received {actual}")
        self.report["http"][f"{route} {status}"] += 1
        if status in (404, 405):
            require("location" not in response.headers, "unexpected redirect")
            return
        require(response.headers.get("cache-control") == "no-store", f"{route} cache policy")
        if status == 401:
            require(response.headers.get("www-authenticate") == "Bearer", "auth challenge")
        if route in ("healthz", "readyz"):
            require(response.text == ("ok" if status == 200 else "unavailable"), route)
        elif status >= 400:
            require(response.json() == {"error": HTTPStatus(status).phrase}, "error redaction")
        elif status == 204:
            require(not response.content, "unexpected body")
        elif route == "scrape":
            require("version=0.0.4" in response.headers["content-type"], "scrape media type")
            return response.text
        else:
            return response.json()

    def register(self, ids=IDS, *, role="LIVE_A", **fields):
        result = self.request("prefixes", dict(token_ids=ids, **fields), role=role, status=201)
        require(set(result) == {"handle", "cache_salt"}, "registration fields")
        key, salt = result["handle"], result["cache_salt"]
        require(key and salt and key not in self.sizes, "invalid registration")
        self.sizes[key] = len(ids) // 16 * 16
        self.private.extend([key, salt])
        return key, salt

    def hint(self, key, expected, *, role="LIVE_A", final=None, **fields):
        result = self.request("hints", dict(handle=key, **fields), role=role)
        require(result == {"decision": expected}, f"expected {expected} hint")
        event = fields.get("event", "typing")
        if expected == "ignored_event":
            event = "other"
        tokens = None if expected in ("off", "ignored_event", "unknown") else self.sizes[key]
        self.records.append(dict(event=event, tokens=tokens, decision=final or expected))

    def metrics(self, role="LIVE_A", **expected):
        deadline = time.monotonic() + 12
        while True:
            result = self.request("metrics", role=role)
            if result["inflight"] == expected.get("inflight", 0):
                break
            require(time.monotonic() < deadline, "inflight deadline")
            time.sleep(0.02)
        require(all(type(n) is int and n >= 0 for n in result.values()), "metric types")
        for key, count in expected.items():
            require(result.get(key, 0) == count, f"tenant metric {key} expected {count}")
        return result

    def check_scrape(self, mode):
        samples = self.request("scrape", role="LIVE_SCRAPE")
        require(not any(item in samples for item in self.private), "scrape disclosure")
        totals = Counter(self.metrics()) + Counter(self.metrics("LIVE_B"))
        expected = Counter(r["decision"] for r in self.records)
        require(len(self.records) == totals["hints"], "aggregate hints")
        for key in DECISIONS:
            require(totals[key] == expected[key], f"aggregate {key}")
            sample = f'kvcue_decisions_total{{mode="{mode}",decision="{key}"}} {expected[key]}'
            require(sample in samples.splitlines(), f"Prometheus {key}")
        for key in ("hints", "prepared_tokens", "handles", "inflight", "warm_ms"):
            name = {"handles": key, "inflight": key, "warm_ms": "warm_seconds_total"}.get(
                key, key + "_total"
            )
            value = totals[key] / 1000 if key == "warm_ms" else totals[key]
            require(f'kvcue_{name}{{mode="{mode}"}} {value}' in samples.splitlines(), name)

    def verify_log(self, mode, style, output, errors):
        require(not any(item in output for item in self.private), "decision log disclosure")
        require(not any(item in errors for item in self.private), "stderr disclosure")
        require("ERROR" not in errors and "Traceback" not in errors, "service stderr")
        expected = []
        for record in self.records:
            fields = dict(mode=mode, **record)
            if style == "json":
                expected.append(json.dumps(fields, separators=(",", ":")))
            elif style == "text":
                parts = [f"{k}={v if v is not None else '-'}" for k, v in fields.items()]
                expected.append("INFO " + " ".join(parts))
        require(Counter(output.splitlines()) == Counter(expected), f"{style} decision log")
        self.report["final"] = Counter(r["decision"] for r in self.records)


@contextmanager
def serve(path, env, report, mode="smart", style="json", *, ready=True, scrape=True, **options):
    path.write_text(config(mode, style, scrape=scrape, **options))
    result = cli(path, env, "check", error=None if ready else "backend unavailable")
    if ready:
        require(result == f"Ready in {mode} mode", "CLI check")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    args = [*COMMAND, "serve", "--config", path.name, "--host", HOST, "--port", str(port)]
    with (
        httpx.Client(base_url=origin(port), trust_env=False, timeout=12) as client,
        subprocess.Popen(args, cwd=path.parent, env=env, text=True, stdout=-1, stderr=-1) as proc,
    ):
        api = API(client, env, report)
        try:
            deadline = time.monotonic() + 15
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    api.request("healthz", role=None)
                    break
                except httpx.ConnectError:
                    time.sleep(0.05)
            else:
                raise Failure("service startup")
            api.request("readyz", role=None, status=200 if ready else 503)
            if scrape:
                api.check_scrape(mode)
            else:
                api.request("scrape", role="LIVE_SCRAPE", status=404)
            yield api
            if scrape:
                api.check_scrape(mode)
        finally:
            proc.terminate()
            try:
                output, errors = proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
        require(proc.returncode in (0, -signal.SIGTERM), "service shutdown")
        api.verify_log(mode, style, output, errors)
        report.update(mode=mode, log=style, shutdown=True)


def validation(api):
    for route in (*POST, "metrics", "scrape"):
        role = "LIVE_SCRAPE" if route == "scrape" else "LIVE_A"
        wrong = "LIVE_A" if route == "scrape" else "LIVE_SCRAPE"
        for denied in (None, wrong):
            api.request(route, role=denied, status=401)
        api.request(route, role=role, params={"query": 1}, status=400)
    for auth in ("Basic invalid", "Bearer invalid"):
        api.request("metrics", role=None, extra=[("Authorization", auth)], status=401)
    api.request("metrics", extra=[("Authorization", "Bearer " + api.env["LIVE_B"])], status=401)
    api.request("metrics/", status=404)
    api.request("forget", method="GET", status=405)
    api.request("prefixes", content=b"{}", status=415)
    for body in (b"{", b"[]", b'{"handle":"h","handle":"h"}', b"\xff", b"[" * 2000):
        api.request(
            "cancel", content=body, extra=[("Content-Type", "application/json")], status=400
        )
    for body in (b" " * 1048577, iter([b" " * 1048576, b" "])):
        api.request(
            "cancel", content=body, extra=[("Content-Type", "application/json")], status=413
        )
    for ids in ([], BLOCK[1:], IDS * 2 + [1], *([t] * 16 for t in (True, 1.5, -1, 2**31))):
        api.request("prefixes", {"token_ids": ids}, status=400)
    for worker in ("missing", "bad/worker", None):
        api.request("prefixes", dict(token_ids=BLOCK, worker=worker), status=400)
    for route in POST:
        api.request(route, {}, status=400)
        api.request(route, {"handle": "h", "tenant": "beta"}, status=400)
    for field, values in {
        "event": ("", "a" * 65, "bad value"),
        "cached_tokens": (None, -1, True),
        "lead_ms": (0, 60001, False),
        "handle": ("", "a" * 129, "invalid handle"),
    }.items():
        for value in values:
            api.request("hints", {"handle": "h", field: value}, status=400)
    require(api.metrics() == dict(handles=0, inflight=0), "invalid requests changed state")


def follow_up(api, worker, salt, label, expected):
    payload = dict(
        model=MODEL,
        prompt=[*IDS, 1],
        cache_salt=salt,
        add_special_tokens=False,
        max_tokens=1,
        temperature=0,
    )
    headers = {"Authorization": "Bearer " + api.env["VLLM_API_KEY"]}
    with httpx.Client(base_url=origin(WORKERS[worker]), headers=headers, trust_env=False) as client:
        response = client.post("/v1/completions", json=payload, timeout=30)
    require(response.status_code == 200, f"{label} HTTP {response.status_code}")
    usage = response.json()["usage"]
    require(usage["prompt_tokens"] == len(IDS) + 1 and usage["completion_tokens"] == 1, label)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    require(type(cached) is int, "missing vLLM cached token count")
    api.report.setdefault("cached_tokens", {})[label] = cached
    require(cached == expected, f"{label} expected {expected} cached tokens")


def smart(path, env, report):
    options = dict(
        max_prefix_tokens=8192,
        min_missing_tokens=2048,
        min_missing_fraction=0.75,
        setup_ms=900,
        ms_per_token=100 / 4096,
        timeout_seconds=10,
        per_tenant_per_minute=1,
    )
    with serve(path, env, report, **options) as api:
        validation(api)
        key, salt = api.register(IDS + [99])
        second, other_salt = api.register(role="LIVE_B")
        short, same_salt = api.register(BLOCK)
        require(salt == same_salt != other_salt, "tenant salts")
        api.hint(key, "unknown", role="LIVE_B")
        for action in ("cancel", "forget", "placement"):
            api.request(action, {"handle": key}, role="LIVE_B", status=204)
        api.hint(short, "short_history", cached_tokens=0)
        api.hint(key, "ignored_event", event="untrusted_event")
        api.hint(key, "unknown_residency")
        for cached in (2048, 4096):
            api.hint(key, "resident_or_short", cached_tokens=cached)
        api.hint(key, "too_late", cached_tokens=0, lead_ms=1)
        api.hint(key, "queued", final="completed", event="focus", cached_tokens=0, lead_ms=60000)
        api.metrics(completed=1, dispatched=1, prepared_tokens=4096, handles=2)
        api.hint(key, "duplicate", cached_tokens=0, lead_ms=60000)
        fresh, _ = api.register()
        api.hint(fresh, "rate_limited", cached_tokens=0, lead_ms=60000)
        api.request("placement", {"handle": key}, status=204)
        # Exact pre-check budget leaves no room for even a successful worker load check.
        api.hint(second, "queued", role="LIVE_B", final="too_late_after_check", cached_tokens=0)
        api.metrics("LIVE_B", too_late_after_check=1, dispatched=0)
        follow_up(api, "default", salt, "after_hint", 4096)
        follow_up(api, "default", other_salt, "other_tenant", 0)
        follow_up(api, "worker_b", salt, "other_worker", 0)
        for action in ("cancel", "cancel", "forget", "forget"):
            api.request(action, {"handle": fresh}, status=204)
        api.hint(fresh, "unknown")
    with serve(path, env, report.setdefault("restart", {"http": Counter()}), **options) as api:
        require(api.metrics() == dict(handles=0, inflight=0), "restart state")
        api.hint(key, "unknown")
        new_key, new_salt = api.register()
        require(new_key != key and new_salt != salt, "restart registration")


def shadow(path, env, report):
    with serve(path, env, report, "shadow", "text", assume_evicted_after_seconds=1) as api:
        key, salt = api.register()
        api.hint(key, "unknown_residency")
        time.sleep(1.05)
        api.hint(key, "queued", final="would_warm", lead_ms=5000)
        api.metrics(estimated_eviction=1, would_warm=1, dispatched=0)
        follow_up(api, "default", salt, "after_shadow", 0)


def active(path, env, report):
    with serve(path, env, report, "active", "off", scrape=False, min_history_tokens=8192) as api:
        key, salt = api.register(worker="worker_b")
        api.hint(key, "queued", final="completed", cached_tokens=0, lead_ms=5000)
        api.metrics(completed=1, prepared_tokens=4096)
        follow_up(api, "worker_b", salt, "pinned_second", 4096)


def limits(path, env, report):
    with serve(
        path,
        env,
        report,
        max_prefix_tokens=4096,
        tokens_per_tenant=4096,
        max_stored_tokens=4112,
        handles_per_tenant=2,
        max_handles=3,
        ttl_seconds=1,
    ) as api:
        # Exhaust the per-tenant and global storage budgets, then the two handle limits.
        full, _ = api.register()
        for role in ("LIVE_A", "LIVE_B"):
            api.request("prefixes", {"token_ids": BLOCK * 2}, role=role, status=503)
        api.request("forget", {"handle": full}, status=204)
        key, _ = api.register(BLOCK)
        api.register(BLOCK)
        api.request("prefixes", {"token_ids": BLOCK}, status=503)
        api.register(BLOCK, role="LIVE_B")
        api.request("prefixes", {"token_ids": BLOCK}, role="LIVE_B", status=503)
        api.metrics(handles=2, registration_limit=2)
        api.metrics("LIVE_B", handles=1, registration_limit=2)
        time.sleep(1.05)
        api.hint(key, "unknown")
        api.metrics(handles=0)
        api.register()


def unavailable(path, env, report):
    # Drop every connection before any health or metrics response.
    with TCPServer((HOST, 0), BaseRequestHandler) as broken:
        workers = {**WORKERS, "default": broken.server_address[1]}
        thread = Thread(target=broken.serve_forever)
        thread.start()
        try:
            with serve(path, env, report, workers=workers, ready=False) as api:
                key, _ = api.register()
                api.hint(key, "queued", final="busy", cached_tokens=0)
                api.metrics(busy=1, dispatched=0)
        finally:
            broken.shutdown()
            thread.join()
        off = report.setdefault("off", {"http": Counter()})
        with serve(path, env, off, "off", workers=workers) as api:
            key, _ = api.register()
            api.hint(key, "off", cached_tokens=0)
            api.metrics(off=1, dispatched=0)


def stalled(path, env, report):
    # Accept TCP handshakes but send no data. Hold the load check open until cancellation.
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        sock.listen()
        workers = {**WORKERS, "default": sock.getsockname()[1]}
        with serve(path, env, report, workers=workers, ready=False, max_inflight=1) as api:
            key, _ = api.register()
            other, _ = api.register(role="LIVE_B", worker="worker_b")
            api.hint(key, "queued", final="cancelled", cached_tokens=0, lead_ms=5000)
            api.metrics(inflight=1)
            api.hint(other, "capacity", role="LIVE_B", cached_tokens=0)
            api.request("cancel", {"handle": key}, status=204)
            api.metrics(cancelled=1, handles=1)
            api.hint(key, "duplicate", cached_tokens=0)
            fresh, _ = api.register()
            api.hint(fresh, "queued", final="timeout", cached_tokens=0, lead_ms=300)
            api.metrics(timeout=1, dispatched=0)


def backend_error(path, env, report):
    with serve(path, env, report, model="kvcue-missing-model") as api:
        key, _ = api.register()
        api.hint(key, "queued", final="backend_error", cached_tokens=0, lead_ms=5000)
        api.metrics(dispatched=1, backend_error=1, completed=0)
        api.request("healthz", role=None)


def main():
    report = {"pass": True, "checks": {}}
    if not os.getenv("VLLM_API_KEY"):
        print(json.dumps({"pass": False, "error": "set VLLM_API_KEY"}))
        return 1
    env = dict(os.environ, **{key: secrets.token_urlsafe(32) for key in ROLES})
    for key in ("PYTHONPATH", "LIVE_MISSING"):
        env.pop(key, None)
    tests = [check_cli, smart, shadow, active, limits, unavailable, stalled, backend_error]
    with TemporaryDirectory() as tmp:
        for test in tests:
            result = {"http": Counter()}
            report["checks"][test.__name__] = result
            try:
                test(Path(tmp) / "kvcue.toml", env, result)
                result["pass"] = True
            except Exception as exc:
                # Exceptions from network clients or subprocesses can include private details.
                trace = traceback.extract_tb(exc.__traceback__)
                result["lines"] = [f.lineno for f in trace if f.filename == __file__]
                result["error"] = str(exc) if isinstance(exc, Failure) else type(exc).__name__
                result["pass"] = report["pass"] = False
    print(json.dumps(report, indent=2))
    return int(not report["pass"])


if __name__ == "__main__":
    raise SystemExit(main())
