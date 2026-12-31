"""Translate KVCue schedules to one-shot AISim requests and compare complete replays."""

import math
from collections import Counter
from statistics import median
from uuid import UUID

from kvcue.experiments.metrics import percentile_rank
from kvcue.serving.plan import MODEL, tokens

VERSION = "0.15.0"
BACKEND = "0.32.0"
HARDWARE = ("h100_sxm", "h200_sxm")
REPLICAS = (1, 2, 4)
BLOCK = 16


def workload(trace):
    """Preserve token-block equality without writing the underlying token IDs."""
    seed = trace["seed"]
    settings = trace["settings"]
    offset = settings["publish_ms"]
    prefixes = [
        tokens(seed, "prefix", i, settings["prefix_tokens"])
        for i in range(len(trace["publishers"]))
    ]
    blocks = {}
    rows = []

    def insert(label, at, prompt, output):
        # A session with multiple rows would serialize arrivals behind prior responses.
        ids = []
        for pos in range(0, len(prompt), BLOCK):
            block = tuple(prompt[pos : pos + BLOCK])
            ids.append(blocks.setdefault(block, len(blocks) + 1))
        rows.append(
            dict(
                session_id=label,
                timestamp=at,
                input_length=len(prompt),
                output_length=output,
                hash_ids=ids,
            )
        )

    for i, prefix in enumerate(prefixes):
        insert(f"prime-{i}", 0, prefix + tokens(seed, "prime", i, 16), 1)
    for i, r in enumerate(trace["pressure"]):
        insert(f"pressure-{i}", offset + r["at_ms"], tokens(seed, "pressure", i, 128), 96)
    for i, r in enumerate(trace["demand"]):
        prompt = prefixes[r["prefix_group"]] + tokens(seed, "suffix", i, r["suffix_tokens"])
        insert(f"demand-{i}", offset + r["arrival_us"] / 1000, prompt, r["output_tokens"])
    return sorted(rows, key=lambda row: row["timestamp"])


def prediction(hardware, replicas, timing, path):
    worker = dict(
        parallelism=dict(replicas=replicas, tensor=1),
        kv_cache=dict(prefix_caching=True, block_size=BLOCK),
    )
    engine = dict(
        mode="aggregated",
        model=MODEL,
        hardware=hardware,
        backend="vllm",
        backend_version=BACKEND,
        context_length=8192,
        workers=dict(aggregated=worker),
    )
    if timing == "fixed":
        worker["timing"] = dict(type="fixed", prefill_ms=15, decode_ms=2)
        worker["kv_cache"]["capacity"] = dict(type="fixed", blocks=8192)
    else:
        engine["ais_perf_model"] = [
            dict(
                worker_type="aggregated",
                estimation_mode="op_level",
                fallback_policy="deny",
                database_mode=timing.upper(),
            )
        ]
    return dict(
        engine=engine,
        traffic=dict(
            source=dict(type="trace", format="mooncake", paths=[str(path)], block_size=BLOCK),
            load=dict(type="trace_timestamps"),
        ),
    )


def identify_dynamo(native, rows):
    """Dynamo 1.8's deterministic runner uses one-based ordinal UUIDs for trace replay."""
    coverage = native["coverage"]
    if not coverage["capture_per_request"] or coverage["per_request_records"] != len(rows):
        raise ValueError("incomplete Dynamo request capture")
    remaining = {i: row["session_id"] for i, row in enumerate(rows, start=1)}
    for record in native["per_request"]:
        ordinal = UUID(record["uuid"]).int
        label = remaining.pop(ordinal, None)
        if label is None or record.get("session_id") not in (None, label):
            raise ValueError("invalid or duplicate Dynamo request ordinal")
        # Preserve the UUID and restore the one-shot input label. The caller also
        # validates timestamp, prompt length, output length and completion by label.
        record["session_id"] = label
    if remaining:
        raise ValueError("missing Dynamo request ordinal")


def verify_control(native, control):
    """Check all single-worker prefill results and quantify foreground decode divergence."""
    expected = {r["session_id"]: r for r in control["per_request"]}
    e2e = []
    for row in native["per_request"]:
        other = expected.pop(row["session_id"])
        if row["first_admission_reused_input_tokens"] != other[
            "first_admission_reused_input_tokens"
        ] or not math.isclose(row["ttft_ms"], other["ttft_ms"], abs_tol=1e-6):
            raise ValueError("single-worker Dynamo replay diverged from the AISim timing control")
        if row["session_id"].startswith("demand-"):
            e2e.append(row["e2e_latency_ms"] - other["e2e_latency_ms"])
    if expected:
        raise ValueError("Dynamo timing control has unmatched records")
    return dict(
        matched_ttft_and_reuse=len(control["per_request"]),
        min_e2e_delta_ms=min(e2e),
        median_e2e_delta_ms=median(e2e),
        max_e2e_delta_ms=max(e2e),
    )


def summarize(native, rows, replicas, plan):
    """Validate terminal records, then measure foreground requests alone."""
    expected = {r["session_id"]: r for r in rows}
    records = native["per_request"]
    if native["completed_requests"] != len(rows) or native["num_requests"] != len(rows):
        raise ValueError("AISim replay did not complete the entire workload")
    demand = []
    for record in records:
        label = record["session_id"]
        row = expected.pop(label, None)
        if (
            row is None
            or record["terminal_status"] != "completed"
            or record["arrival_time_ms"] != row["timestamp"]
            or record["input_length"] != row["input_length"]
            or record["output_length"] != row["output_length"]
            or record["decode_worker_idx"] not in range(replicas)
            or not 0 <= record["first_admission_reused_input_tokens"] <= row["input_length"]
            or not math.isfinite(record["ttft_ms"])
            or not 0 <= record["ttft_ms"] <= record["e2e_latency_ms"]
        ):
            raise ValueError("AISim result does not match the scheduled workload")
        if label.startswith("prime-") and record["terminal_time_ms"] >= plan.publish_ms:
            raise ValueError("priming overlapped the measurement window")
        if label.startswith("demand-"):
            demand.append(record)
    if expected or len(demand) != plan.requests:
        raise ValueError("missing AISim terminal records")
    times = sorted(r["ttft_ms"] for r in demand)
    duration = max(r["terminal_time_ms"] for r in demand) - min(
        r["arrival_time_ms"] for r in demand
    )
    return dict(
        completed=len(demand),
        total_requests=len(rows),
        by_worker=dict(Counter(r["decode_worker_idx"] for r in demand)),
        ttft_ms={f"p{p}": times[percentile_rank(p, len(times)) - 1] for p in (50, 95, 99)},
        on_time=sum(t <= plan.slo_ms for t in times),
        demand_rps=1000 * len(demand) / duration,
        local_reuse_pct=100
        * sum(r["first_admission_reused_input_tokens"] for r in demand)
        / sum(r["input_length"] for r in demand),
    )


def comparisons(results):
    """Median of within-seed differences, preserving the paired values for inspection."""
    index = {(r["scenario"], r["hardware"], r["workers"], r["seed"]): r for r in results}
    seeds = sorted({r["seed"] for r in results})
    pairs = []
    for scenario, hw, n in sorted({key[:3] for key in index}):
        baselines = []
        if n != 1:
            baselines.append((hw, 1))
        if hw == HARDWARE[1]:
            baselines.append((HARDWARE[0], n))
        for base_hw, base_n in baselines:
            deltas = []
            for seed in seeds:
                candidate = index[scenario, hw, n, seed]
                baseline = index[scenario, base_hw, base_n, seed]
                if candidate["trace_sha256"] != baseline["trace_sha256"]:
                    raise ValueError("paired runs used different inputs")
                deltas.append(candidate["ttft_ms"]["p95"] - baseline["ttft_ms"]["p95"])
            pairs.append(
                dict(
                    scenario=scenario,
                    candidate=f"{hw} × {n}",
                    baseline=f"{base_hw} × {base_n}",
                    p95_delta_ms=dict(zip(seeds, deltas, strict=True)),
                    median_delta_ms=median(deltas),
                )
            )
    return pairs
