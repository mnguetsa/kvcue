"""Two sequential CPU workers sharing only an on-disk prefix and pinned weights."""

import os
from pathlib import Path
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from kvcue.validation.cpu import compare, decode, encode, greedy, step
from kvcue.validation.transport import Identity

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
]
ATOL, RTOL = 1e-3, 1e-4
STEPS = 8
PUBLIC = (
    "Public field guide. A solar panel converts sunlight to electricity. "
    "A battery stores energy for later use. A controller regulates charging. "
)
QUESTION = "\nQuestion: What does the battery store?\nAnswer:"


def elapsed_ms(start):
    return (perf_counter_ns() - start) / 1e6


def publish(model, identity, path):
    prefix = torch.tensor([identity.prefix])
    start = perf_counter_ns()
    _, cache = step(model, prefix)
    prefill = elapsed_ms(start)
    start = perf_counter_ns()
    frame = encode(identity, cache)
    encode_ms = elapsed_ms(start)
    start = perf_counter_ns()
    with path.open("wb") as target:
        target.write(frame)
        target.flush()
        os.fsync(target.fileno())
    return dict(
        prefill_ms=prefill, encode_ms=encode_ms, write_ms=elapsed_ms(start), frame_bytes=len(frame)
    )


def first_token(model, identity, path, prompt, suffix, mode):
    start = perf_counter_ns()
    cache = None
    read_ms = restore_ms = 0.0
    tokens = prompt
    if mode != "cold":
        frame = path.read_bytes()
        read_ms = elapsed_ms(start)
        restore = perf_counter_ns()
        cache = decode(identity, frame)
        restore_ms = elapsed_ms(restore)
        tokens = suffix
    ready = perf_counter_ns()
    logits, _ = step(model, tokens, cache)
    token = logits.argmax(-1).item()
    end = perf_counter_ns()
    clock = ready if mode == "prepared" else start
    return logits, dict(
        mode=mode,
        read_ms=read_ms,
        restore_ms=restore_ms,
        inference_ms=(end - ready) / 1e6,
        ttft_ms=(end - clock) / 1e6,
        with_preparation_ms=(end - start) / 1e6,
        first_token=token,
    )


def consume(model, identity, path, suffix, repeats):
    prompt = torch.cat((torch.tensor([identity.prefix]), suffix), dim=1)
    modes = ("cold", "demand", "prepared")
    for mode in modes:
        first_token(model, identity, path, prompt, suffix, mode)
    rows = []
    for trial in range(repeats):
        # Rotate which path runs first. No KV object survives into the next call.
        offset = trial % len(modes)
        outputs = {}
        for mode in modes[offset:] + modes[:offset]:
            scores, row = first_token(model, identity, path, prompt, suffix, mode)
            outputs[mode] = scores
            rows.append(dict(trial=trial, **row))
        for mode in ("demand", "prepared"):
            compare(outputs["cold"], outputs[mode], atol=ATOL, rtol=RTOL)

    # Check the whole vocabulary at each step outside the TTFT interval.
    reference = greedy(model, prompt, None, STEPS)
    resumed = greedy(model, suffix, decode(identity, path.read_bytes()), STEPS)
    error = compare(reference, resumed, atol=ATOL, rtol=RTOL)
    return dict(
        suffix_tokens=suffix.numel(),
        samples=rows,
        max_abs_error=error,
        greedy_tokens=reference.argmax(-1).tolist(),
    )


@torch.inference_mode()
def worker(role: str, weights: Path, storage: Path, lengths, threads, repeats):
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = Qwen3ForCausalLM.from_pretrained(
        weights,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).eval()
    config = model.config
    base = tokenizer.encode(PUBLIC, add_special_tokens=False)
    suffix = torch.tensor([tokenizer.encode(QUESTION, add_special_tokens=False)])
    cases = {}
    for length in lengths:
        prefix = tuple((base * (length // len(base) + 1))[:length])
        identity = Identity(
            MODEL,
            REVISION,
            "float32",
            "public:solar-v1",
            prefix,
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.head_dim,
        )
        path = storage / f"{length}.kv"
        if role == "source":
            publish(model, identity, path)
            samples = [publish(model, identity, path) for _ in range(repeats)]
            cases[length] = dict(
                layers=identity.layers,
                kv_heads=identity.kv_heads,
                head_dim=identity.head_dim,
                source=samples,
                kv_bytes=2 * identity.layers * identity.kv_heads * identity.head_dim * length * 4,
            )
        elif role == "destination":
            cases[length] = consume(model, identity, path, suffix, repeats)
        else:
            raise ValueError("unknown CPU worker")
    return cases
