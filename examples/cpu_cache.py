"""Verify real KV reuse on CPU with a tiny randomly initialized Qwen3.

Run python examples/cpu_cache.py with kvcue, torch and transformers installed.
No weights, tokenizer, serving process or network access are needed.
"""

import asyncio

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from kvcue import KVCue, Settings


class CPUBackend:
    """One-use KV entries for a single controlled replay."""

    def __init__(self):
        config = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=128,
        )
        self.model = Qwen3ForCausalLM(config).cpu().eval()
        self.entries = {}

    async def busy(self) -> bool:
        return False  # This example has one idle worker.

    async def healthy(self) -> bool:
        return True

    async def aclose(self) -> None:
        self.entries.clear()

    @torch.inference_mode()
    def _prefill(self, tokens):
        return self.model(torch.tensor([tokens]), use_cache=True).past_key_values

    async def warm(self, token_ids: tuple[int, ...], *, cache_salt: str) -> None:
        cache = await asyncio.to_thread(self._prefill, token_ids)
        self.entries[cache_salt, token_ids] = cache

    @torch.inference_mode()
    def predict(self, prefix, suffix, *, cache_salt):
        # Transformers extends the cache in place. Consume it once.
        cache = self.entries.pop((cache_salt, prefix), None)
        reused = cache.get_seq_length() if cache is not None else 0
        tokens = suffix if reused else prefix + suffix
        outputs = self.model(torch.tensor([tokens]), past_key_values=cache, use_cache=True)
        return outputs.logits[0, -1], reused


async def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    worker = CPUBackend()
    prefix, suffix = tuple(range(1, 33)), (40, 41, 42)
    settings = Settings(mode="active", min_missing_tokens=16, timeout_seconds=10)
    async with KVCue({"default": worker}, settings=settings) as cue:
        handle = cue.register("alpha", prefix)
        decision = cue.hint("alpha", handle, cached_tokens=0, lead_ms=10_000)
        if decision != "queued":
            raise RuntimeError(f"Unexpected decision {decision}")
        await cue.drain()  # Synchronize this test only. Real requests should never wait.

        # The second tenant sends identical tokens but must compute the entire prompt.
        fresh, other = worker.predict(prefix, suffix, cache_salt=cue.cache_salt("beta"))
        cached, own = worker.predict(prefix, suffix, cache_salt=cue.cache_salt("alpha"))
        if other != 0 or own != len(prefix):
            raise RuntimeError("Unexpected cross-tenant hit or missing KV")
        torch.testing.assert_close(cached, fresh, rtol=1e-4, atol=1e-5)
        if cached.argmax() != fresh.argmax():
            raise RuntimeError("Next token changed")
        print(f"Same tenant reused {own} tokens. Other tenant reused {other}.")
        print("Logits agree within tolerance. The next token matches.")


if __name__ == "__main__":
    asyncio.run(main())
