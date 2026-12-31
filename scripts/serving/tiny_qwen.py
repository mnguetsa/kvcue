"""Create a seeded, untrained Qwen3 safetensors checkpoint without network access."""

import argparse
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = Qwen3Config(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Qwen3ForCausalLM(config).eval()
    args.out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.out, safe_serialization=True)
    count = sum(p.numel() for p in model.parameters())
    print(f"Saved {count:,} untrained parameters to {args.out.resolve()}")


if __name__ == "__main__":
    main()
