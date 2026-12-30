"""Real, unpadded Qwen3 inference on CPU. Only public fixture state crosses workers."""

import torch
from safetensors.torch import load, save
from transformers import DynamicCache

from kvcue.validation.transport import Identity, pack, unpack


def _validate(identity: Identity, tensors: dict) -> None:
    expected = {f"{kind}.{i}" for i in range(identity.layers) for kind in ("k", "v")}
    if tensors.keys() != expected:
        raise ValueError("unexpected KV tensor names or layer count")
    shape = (1, identity.kv_heads, len(identity.prefix), identity.head_dim)
    for tensor in tensors.values():
        if tensor.shape != shape or str(tensor.dtype) != "torch." + identity.dtype:
            raise ValueError("incompatible KV tensor shape or dtype")


def encode(identity: Identity, cache: DynamicCache) -> bytes:
    tensors = {}
    for i, (key, value) in enumerate(cache.to_legacy_cache()):
        tensors[f"k.{i}"] = key.contiguous()
        tensors[f"v.{i}"] = value.contiguous()
    _validate(identity, tensors)
    return pack(identity, save(tensors))


def decode(identity: Identity, frame: bytes) -> DynamicCache:
    tensors = load(unpack(identity, frame))
    _validate(identity, tensors)
    cache = DynamicCache()
    for i in range(identity.layers):
        cache.update(tensors[f"k.{i}"], tensors[f"v.{i}"], i)
    return cache


def step(model, tokens, cache=None):
    """Continue at the cached length. Qwen derives positions for this unpadded batch."""
    output = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return output.logits[:, -1, :], output.past_key_values


def greedy(model, tokens, cache, count):
    logits = []
    for _ in range(count):
        scores, cache = step(model, tokens, cache)
        logits.append(scores)
        tokens = scores.argmax(dim=-1, keepdim=True)
    return torch.cat(logits)


def compare(reference, resumed, *, atol, rtol):
    if not torch.isfinite(reference).all() or not torch.isfinite(resumed).all():
        raise ValueError("nonfinite model output")
    if not torch.equal(reference.argmax(-1), resumed.argmax(-1)):
        raise ValueError("greedy token mismatch")
    torch.testing.assert_close(resumed, reference, rtol=rtol, atol=atol)
    return (reference - resumed).abs().max().item()
