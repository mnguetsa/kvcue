"""Open-loop traffic. Identical prefix groups stand for identical token prefixes."""

import json
from dataclasses import asdict
from pathlib import Path
from random import Random

from kvcue.contracts import Request, Trace


def generate(seed: int, count: int) -> Trace:
    if count < 1:
        raise ValueError("requests must be positive")
    rng = Random(seed)
    requests = []
    arrival = 1000
    for _ in range(count):
        requests.append(
            Request(
                arrival_us=arrival,
                prefix_group=rng.randrange(16),
                prefix_tokens=256,
                suffix_tokens=rng.randint(16, 64),
                output_tokens=rng.choice((4, 8, 16)),
            )
        )
        arrival += rng.randint(10_000, 40_000)
    return Trace(seed, tuple(requests))


def save_trace(trace: Trace, path: Path) -> None:
    data = {"version": 1, **asdict(trace)}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_trace(path: Path) -> Trace:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("expected KVCue trace version 1")
    try:
        return Trace(data["seed"], tuple(Request(**row) for row in data["requests"]))
    except (TypeError, KeyError) as exc:
        raise ValueError(f"invalid KVCue trace: {exc}") from exc
