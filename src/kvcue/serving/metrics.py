"""Read the pinned workers' Prometheus counters without persisting tenant labels."""

import math
import re
from http.client import HTTPConnection

ENGINE = (
    "vllm:external_prefix_cache_hits_total",
    "vllm:prefix_cache_hits_total",
    "vllm:request_success_total",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:prompt_tokens_total",
    "vllm:num_requests_waiting",
    "vllm:num_requests_running",
)
MP = (
    # The pinned OpenTelemetry Prometheus exporter adds the unit before
    # "_total". Keep both spellings separate for unit-less exporters.
    "lmcache_mp_l1_read_chunks_total",
    "lmcache_mp_l1_write_chunks_total",
    "lmcache_mp_l2_store_completed_objects_chunks_total",
    "lmcache_mp_l2_prefetch_load_completed_chunks_total",
    "lmcache_mp_l1_evicted_chunks_total",
    "lmcache_mp_l2_evicted_objects_chunks_total",
    "lmcache_mp_l2_prefetch_lookup_requests_total",
    "lmcache_mp_l2_prefetch_load_submitted_objects_chunks_total",
    "lmcache_mp_l2_store_bytes_total",
    "lmcache_mp_l2_store_completed_objects_total",
    "lmcache_mp_l2_prefetch_load_completed_total",
    "lmcache_mp_l1_evicted_total",
    "lmcache_mp_l2_evicted_objects_total",
    "lmcache_mp_l2_prefetch_failure_total",
)
MAX_BODY = 8 * 1024**2


def scrape(port: int) -> str:
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/metrics", headers={"Accept": "text/plain"})
        response = conn.getresponse()
        data = response.read(MAX_BODY + 1)
        if response.status != 200 or len(data) > MAX_BODY:
            raise RuntimeError(f"invalid metrics response on port {port}")
        return data.decode()
    finally:
        conn.close()


def parse(body: str, *, engine: bool) -> tuple[str | None, dict]:
    values = {}
    workers = set()
    for line in body.splitlines():
        if line.startswith("#") or not line:
            continue
        name = re.split(r"[\s{]", line, maxsplit=1)[0]
        # LMCache's vllm:lmcache_mp_* series have their own process identifiers.
        if engine and name.startswith("vllm:") and not name.startswith("vllm:lmcache_mp_"):
            # Dynamo 1.8 attaches worker_id as bare hexadecimal to engine
            # metrics. The instance-pinning header takes a decimal ID.
            worker = re.search(r'(?:\{|,) *worker_id="([0-9a-fA-F]+)"', line)
            if worker:
                workers.add(str(int(worker[1], 16)))
        if name not in (ENGINE if engine else MP):
            continue
        fields = line.rsplit("}", 1)[-1].split()
        value = float(fields[0] if "}" in line else fields[1])
        if math.isfinite(value) and value >= 0:
            values[name] = values.get(name, 0) + value
    if engine and len(workers) != 1:
        raise RuntimeError("expected one Dynamo worker_id on each vLLM metrics port")
    return next(iter(workers), None), values


def snapshot(engine_ports, cache_ports):
    result = {}
    for i, port in enumerate(engine_ports):
        worker, metrics = parse(scrape(port), engine=True)
        if worker in result:
            raise RuntimeError("expected two distinct vLLM workers")
        if cache_ports:
            _, cache = parse(scrape(cache_ports[i]), engine=False)
            metrics.update(cache)
        result[worker] = metrics
    return result


def changes(before: dict, after: dict) -> dict:
    if before.keys() != after.keys():
        raise RuntimeError("worker set changed during measurement")
    result = {}
    for worker, old in before.items():
        new = after[worker]
        counters = {}
        for key in old.keys() | new.keys():
            if key.startswith("vllm:num_requests_"):
                continue
            if key not in new or new[key] < old.get(key, 0):
                raise RuntimeError("counter reset during measurement")
            # A newly materialized Prometheus series may begin on first use.
            counters[key] = new[key] - old.get(key, 0)
        result[worker] = counters
    return result
