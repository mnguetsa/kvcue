"""Functional checks for two sequential CPU replicas with independent LMCache L1s."""

import hashlib
import json
import math
import time
from random import Random

CHUNK = 64
OUTPUT = 4
SCOPES = {"demand": "", "prefetch": "", "private": "tenant-a"}


def prefix(group):
    # Keep token IDs in range for tiny Qwen3 validation checkpoints too.
    rng = Random(f"kvcue-cpu-v1/{group}")
    return [rng.randrange(8, 128) for _ in range(CHUNK)]


def options(model, port, dtype, revision):
    return dict(
        model=model,
        revision=revision,
        dtype=dtype,
        skip_tokenizer_init=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        disable_hybrid_kv_cache_manager=True,
        disable_log_stats=False,
        kv_cache_memory_bytes=64 << 20,
        block_size=32,
        max_model_len=128,
        max_num_seqs=1,
        max_num_batched_tokens=128,
        kv_transfer_config={
            "kv_connector": "LMCacheMPConnector",
            "kv_role": "kv_both",
            "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
            "kv_connector_extra_config": {
                "lmcache.mp.host": "tcp://127.0.0.1",
                "lmcache.mp.port": port,
                "lmcache.mp.mp_transfer_mode": "lmcache_driven",
                "lmcache.mp.use_vmm_api": False,
            },
        },
    )


def generate(engine, params, group, scope, *, source=False):
    suffix = [13, 17, 19, 23] if source else [31, 37, 41, 43]
    ids = prefix(group) + suffix
    prompt = {"prompt_token_ids": ids}
    if scope:
        prompt["cache_salt"] = scope
    start = time.perf_counter()
    (response,) = engine.generate([prompt], params, use_tqdm=False)
    elapsed = time.perf_counter() - start
    (completion,) = response.outputs
    output = list(completion.token_ids)
    if not response.finished or list(response.prompt_token_ids) != ids or len(output) != OUTPUT:
        raise RuntimeError("vLLM changed the prompt or did not finish generation")
    cached = response.num_cached_tokens
    if type(cached) is not int or cached not in (0, CHUNK):
        raise RuntimeError("Missing or unexpected vLLM cached-token count")
    latency = getattr(response.metrics, "first_token_latency", None)
    return dict(
        cached_tokens=cached,
        output_sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest(),
        output_tokens=len(output),
        generation_ms=elapsed * 1000,
        ttft_ms=latency * 1000 if latency and math.isfinite(latency) and latency > 0 else None,
    )


def publish(engine, params):
    rows = {}
    for group, scope in SCOPES.items():
        rows[group] = generate(engine, params, group, scope, source=True)
        if rows[group]["cached_tokens"]:
            raise RuntimeError("Expected a fresh source cache")
    return rows


def validate(engine, params, cache, model, other_revision):
    """Compare each resumed request with a cold run of the identical prompt."""
    rows = {}
    for group, scope in SCOPES.items():
        # A distinct salt forces a cold reference without clearing shared L2.
        # For the private probe it also tests that tenant B cannot load tenant A's KV.
        cold_scope = "tenant-b" if group == "private" else f"cold-{group}"
        row = rows[group] = {}
        if group == "private":
            negative = cache.prefetch(model, prefix(group), cold_scope)
            if negative != {"status": "completed", "found_keys": 0, "total_keys": 1}:
                raise RuntimeError("Private prefetch isolation failed")
            row["other_scope_warm"] = negative
        cold = row["cold"] = generate(engine, params, group, cold_scope)
        if cold["cached_tokens"] != 0:
            raise RuntimeError(f"Unexpected cross-scope reuse in {group}")
        if group == "prefetch":
            mismatch = other_revision.prefetch(model, prefix(group), scope)
            if mismatch != {"status": "completed", "found_keys": 0, "total_keys": 1}:
                raise RuntimeError("Model revision isolation failed")
            row["other_revision_warm"] = mismatch
            start = time.perf_counter()
            warm = cache.prefetch(model, prefix(group), scope)
            row["warm_ms"] = (time.perf_counter() - start) * 1000
            row["warm"] = warm
            if warm != {"status": "completed", "found_keys": 1, "total_keys": 1}:
                raise RuntimeError("Target LMCache did not load the public chunk from shared L2")
        resumed = row["resumed"] = generate(engine, params, group, scope)
        if resumed["cached_tokens"] != CHUNK:
            raise RuntimeError(f"vLLM did not reuse the full external chunk in {group}")
        if cold["output_sha256"] != resumed["output_sha256"]:
            raise RuntimeError(f"Cold and resumed greedy outputs differ in {group}")
    return rows
