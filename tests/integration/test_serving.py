"""Wire-level serving tests. Synthetic HTTP responses supply no performance evidence."""

import json
import socket
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Lock, Thread
from types import SimpleNamespace

import pytest

from kvcue.serving.plan import ARMS, CACHE_MODEL, CHUNK, MODEL, REVISION, Plan, schedule
from kvcue.serving.probes import Endpoints
from kvcue.serving.report import read_arm, summarize
from kvcue.serving.run import execute, write

SOURCE, TARGET = "26", "43"
PREFETCH = "/cache/prefetches"
FIELDS = {
    "model_name": {"type": "string"},
    "world_size": {"type": "integer"},
    "token_ids": {"type": "array", "items": {"type": "integer"}},
    "cache_salt": {"type": "string"},
    "tags": {"type": "object"},
}
POST = {
    "requestBody": {"content": {"application/json": {"schema": {"properties": FIELDS}}}},
    "responses": {"202": {}},
}
API = {
    "paths": {
        PREFETCH: {"post": POST},
        PREFETCH + "/{request_id}": {"get": {"responses": {"200": {}}}},
    }
}


@contextmanager
def fixture_services(monkeypatch):
    state = SimpleNamespace(shared=True, fail_warm=False, leak=False, jobs={}, warms=[], pins=[])
    local, published = defaultdict(set), set()
    external = Counter()
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, status=200, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.end_headers()
            try:
                self.wfile.write((json.dumps(body) if isinstance(body, dict) else body).encode())
            except (BrokenPipeError, ConnectionResetError):
                # The client closes on a 503 header before reading the private error body.
                if status != 503:
                    raise

        def do_GET(self):
            port = self.server.server_port
            if self.path == "/v1/models":
                return self.reply({"data": [{"id": MODEL}]})
            if self.path == "/openapi.json":
                return self.reply(API)
            if self.path == "/metrics":
                if port in endpoints.workers:
                    node = (SOURCE, TARGET)[endpoints.workers.index(port)]
                    name = "vllm:external_prefix_cache_hits_total"
                    line = f'{name}{{worker_id="{int(node):x}"}} {external[node]}'
                else:
                    line = f"lmcache_mp_l2_prefetch_load_completed_total {len(state.warms)}"
                return self.reply(line, kind="text/plain")
            job = state.jobs.pop(self.path, None)
            return self.reply(job or {}, 200 if job else 404)

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                if self.path == PREFETCH and self.server.server_port == endpoints.caches[1]:
                    return self.warm(data)
                if self.path == "/v1/completions" and self.server.server_port == endpoints.frontend:
                    return self.generate(data)
                self.reply({}, 404)

        def warm(self, data):
            if data.get("model_name") != CACHE_MODEL:
                return self.reply({"detail": "wrong cache namespace"}, 422)
            if data.get("tags") != {"revision": REVISION}:
                return self.reply({"detail": "wrong model revision"}, 422)
            ids = data["token_ids"]
            state.warms.append(len(ids))
            if state.fail_warm and len(state.warms) > 1:
                return self.reply({"detail": "private error body"}, 503)
            job = str(len(state.warms))
            chunks = len(ids) // CHUNK
            hit = (data["cache_salt"], tuple(ids)) in published
            state.jobs[f"{PREFETCH}/{job}"] = dict(
                status="completed",
                request_id=job,
                found_keys=chunks if hit else 0,
                total_keys=chunks,
            )
            self.reply(dict(status="submitted", request_id=job, chunks=chunks), 202)

        def generate(self, data):
            if data.get("model") != MODEL:
                return self.reply({"detail": "wrong serving model"}, 422)
            pin = self.headers.get("x-dynamo-worker-instance-id")
            node = pin or TARGET
            prompt = data["prompt"]
            length = data["max_tokens"]
            state.pins.append((length, pin))
            count = len(prompt) // CHUNK * CHUNK
            salt = "" if state.leak else data["nvext"].get("cache_salt", "")
            key = salt, tuple(prompt[:count])
            cached = count if key in local[node] else 0
            if state.shared and not cached and key in published:
                external[node] += count
                cached = count
            local[node].add(key)
            published.add(key)
            extension = dict(
                worker_id=dict(prefill_worker_id=node, decode_worker_id=node),
                prompt_token_ids=prompt,
                completion_token_ids=[11] * length,
            )
            usage = dict(
                prompt_tokens=len(prompt),
                completion_tokens=length,
                prompt_tokens_details=dict(cached_tokens=cached),
            )
            event = dict(choices=[dict(text="", finish_reason="length")], nvext=extension)
            self.reply(
                f"data: {json.dumps(event)}\n\n"
                f"data: {json.dumps(dict(usage=usage))}\n\ndata: [DONE]\n\n",
                kind="text/event-stream",
            )

    # Each role gets its own loopback port. In sandboxes without bind permission,
    # connect client and server sockets directly, preserving HTTP parsing on both sides.
    with ExitStack() as cleanup:
        servers = [
            cleanup.enter_context(HTTPServer(("127.0.0.1", 0), Handler, bind_and_activate=False))
            for _ in range(5)
        ]
        try:
            for server in servers:
                server.request_queue_size = 64
                server.server_bind()
                server.server_activate()
                Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
                cleanup.callback(server.shutdown)
            ports = [server.server_port for server in servers]
        except PermissionError:
            ports = list(range(8000, 8005))
            for server, port in zip(servers, ports, strict=True):
                server.server_port = port

            def connect(conn):
                conn.sock, peer = socket.socketpair()
                conn.sock.settimeout(conn.timeout)
                address = (conn.host, conn.port)
                server = servers[ports.index(conn.port)]
                Thread(target=server.process_request, args=(peer, address), daemon=True).start()

            monkeypatch.setattr(HTTPConnection, "connect", connect)
        endpoints = Endpoints(ports[0], tuple(ports[1:3]), tuple(ports[3:]))
        state.endpoints = endpoints
        yield state


@pytest.fixture
def stack(monkeypatch):
    with fixture_services(monkeypatch) as services:
        yield services


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("arm", ["local", "shared", "server", "client"])
def test_serving_arms(tmp_path, stack, arm):
    stack.shared = arm != "local"
    plan = Plan(requests=18, pair_gap_ms=28, lead_ms=40, publish_ms=1)
    trace = schedule(plan, 42, "busy-owner" if arm == "client" else "cross-client")
    root = tmp_path / arm
    assert execute(root, trace, arm, stack.endpoints) == 0
    result = read_arm(root, arm, trace)
    assert result["alternate_worker"] == plan.requests
    assert (result["p95_pressure_lag_ms"] is not None) == bool(trace["pressure"])
    assert result["l2_chunks_on_target"] == (len(stack.warms) - 1 if stack.shared else None)
    assert (
        result["external_tokens_on_target"] > 0
        if stack.shared
        else result["external_tokens_on_target"] == 0
    )
    check = json.loads((root / "probe.json").read_text())
    assert check["workers"] == [SOURCE, TARGET]
    assert check["isolation"] == "observed"
    assert check["public_target"]["cached_tokens"] == (CHUNK if stack.shared else 0)
    publications = json.loads((root / "publication.json").read_text())
    assert len(publications) == len(trace["publishers"])
    assert all(r["worker"] == SOURCE and r["cached_tokens"] == 0 for r in publications)
    pressure = rows(root / "pressure.jsonl")
    assert len(pressure) == len(trace["pressure"]) == stack.pins.count((96, SOURCE))
    demand = rows(root / "demand.jsonl")
    assert len(demand) == plan.requests == stack.pins.count((8, None))
    assert all(r["prompt_verified"] and r["output_tokens"] == 8 for r in demand)
    assert all(r["worker"] == TARGET and r["ttft_source"] == "completion_token_ids" for r in demand)
    hints = rows(root / "hints.jsonl")
    assert not stack.jobs
    if arm in ("client", "server"):
        assert len(hints) == len(trace[arm])
        assert any(h["status"] == "completed" and h["found_keys"] == 2 for h in hints)
        assert stack.warms[0] == CHUNK and stack.warms[1] == plan.prefix_tokens
    else:
        assert not hints and stack.warms == ([CHUNK] if stack.shared else [])


def test_warm_failure_does_not_block_demand(tmp_path, stack):
    stack.fail_warm = True
    root = tmp_path / "failed-warm"
    trace = schedule(Plan(requests=2, publish_ms=1), 42, "cross-client")
    assert execute(root, trace, "client", stack.endpoints) == 0
    result = read_arm(root, "client", trace)
    assert result["errors"] == 0 and result["warm_outcomes"]["error"] > 0
    hints = rows(root / "hints.jsonl")
    assert any(h.get("error") == "LMCacheError" for h in hints)
    assert "private error body" not in str(hints)
    assert all(r["cached_tokens"] == 512 for r in rows(root / "demand.jsonl"))


def test_preflight_refuses_private_reuse(tmp_path, stack):
    stack.leak = True
    trace = schedule(Plan(requests=2, publish_ms=1), 42, "cross-client")
    with pytest.raises(RuntimeError, match="isolated"):
        execute(tmp_path / "leak", trace, "client", stack.endpoints)
    assert (8, None) not in stack.pins


def test_paired_report_recovers_saved_results_and_rejects_mismatches(tmp_path, monkeypatch):
    plan = Plan(requests=18, pair_gap_ms=30, lead_ms=40, publish_ms=1)
    trace = schedule(plan, 67, "cross-client")
    root = tmp_path / "cross-client" / "67"
    root.mkdir(parents=True)
    write(
        tmp_path / "study.json",
        dict(
            mode="serving",
            schema=1,
            model=MODEL,
            revision=REVISION,
            settings=vars(plan),
            seeds=[67],
            scenarios=["cross-client"],
            image="test-fixture",
        ),
    )
    write(tmp_path / "host.json", dict(image="test-fixture", id="fixture", gpus=["fake0", "fake1"]))
    write(root / "schedule.json", trace)
    for arm in ARMS:
        with fixture_services(monkeypatch) as services:
            services.shared = arm != "local"
            execute(root / arm, trace, arm, services.endpoints)
    report = summarize(tmp_path)
    assert "client minus server" in report and "withheld" not in report
    assert len(json.loads((tmp_path / "summary.json").read_text())) == 4
    assert summarize(tmp_path) == report
    path = root / "client" / "hints.jsonl"
    hints = rows(path)
    next(h for h in hints if h["charged_bytes"])["charged_bytes"] = 0
    path.write_text("".join(json.dumps(h) + "\n" for h in hints))
    with pytest.raises(ValueError, match="charge"):
        summarize(tmp_path)
    assert (tmp_path / "report.md").read_text() == report
