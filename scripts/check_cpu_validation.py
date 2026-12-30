"""Offline CPU checks with a tiny, randomly initialized Qwen3 model."""

import unittest
from dataclasses import replace

import torch
from safetensors.torch import save
from transformers import Qwen3Config, Qwen3ForCausalLM

from kvcue.validation.cpu import decode, encode, step
from kvcue.validation.transport import Identity, pack

ID = Identity("tiny-qwen3", "seed-7", "float32", "private:a", (3, 4, 5), 2, 2, 8)


class CPUValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        config = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=ID.layers,
            num_attention_heads=4,
            num_key_value_heads=ID.kv_heads,
            head_dim=ID.head_dim,
            max_position_embeddings=64,
            attn_implementation="eager",
        )
        cls.model = Qwen3ForCausalLM(config).eval()
        cls.prefix = torch.tensor([ID.prefix])
        with torch.inference_mode():
            _, cls.source = step(cls.model, cls.prefix)
            cls.frame = encode(ID, cls.source)

    def test_round_trip_and_private_scope(self):
        restored = decode(ID, self.frame)
        torch.testing.assert_close(
            restored.to_legacy_cache(), self.source.to_legacy_cache(), rtol=0, atol=0
        )
        with self.assertRaises(ValueError):
            decode(replace(ID, scope="private:b"), self.frame)

    @torch.inference_mode()
    def test_resumed_generation_matches_uncached_forward(self):
        cache = decode(ID, self.frame)
        tokens = torch.tensor([[9, 10]])
        full = self.prefix
        for _ in range(4):
            full = torch.cat((full, tokens), dim=1)
            expected = self.model(input_ids=full, use_cache=False).logits[:, -1, :]
            actual, cache = step(self.model, tokens, cache)
            self.assertEqual(cache.get_seq_length(), full.shape[1])
            # FP32 matrix products can round differently for different input lengths.
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            tokens = actual.argmax(-1, keepdim=True)
            self.assertTrue(torch.equal(tokens, expected.argmax(-1, keepdim=True)))

    def test_valid_envelope_with_invalid_tensor_layout(self):
        tensors = {
            f"{kind}.{i}": torch.zeros(1, ID.kv_heads, len(ID.prefix), ID.head_dim)
            for kind in ("k", "v")
            for i in range(ID.layers)
        }
        key = tensors["k.0"]
        missing = tensors.copy()
        missing.pop("v.1")
        for problem, invalid in {
            "missing": missing,
            "extra": {**tensors, "k.2": key.clone()},
            "dtype": {**tensors, "k.0": key.half()},
            "shape": {**tensors, "k.0": key.transpose(1, 2).contiguous()},
        }.items():
            with self.subTest(problem=problem):
                frame = pack(ID, save(invalid))
                with self.assertRaises(ValueError):
                    decode(ID, frame)


if __name__ == "__main__":
    unittest.main()
