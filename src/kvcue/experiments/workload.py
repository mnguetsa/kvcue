"""Open-loop traffic with client-private and explicitly shared prefix groups."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from random import Random

from kvcue.contracts import Hint, Request, Trace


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


def generate_clients(seed: int, count: int, clients: int, lead_ms: int = 100) -> Trace:
    """Keep the original arrivals. Offer a hint for the latest known compatible prefix."""
    if clients < 1 or lead_ms < 0:
        raise ValueError("clients must be positive and lead time nonnegative")
    base = generate(seed, count)
    requests = tuple(
        replace(r, client_id=f"client-{i % clients}") for i, r in enumerate(base.requests)
    )
    trace = Trace(seed, requests, public_prefixes=tuple(range(8)))
    known = {}
    hints = []
    prior = 0
    for i, request in enumerate(requests):
        now = request.arrival_us - lead_ms * 1000
        while prior < i and requests[prior].arrival_us < now:
            known[trace.prefix_label(requests[prior])] = prior
            prior += 1
        source = known.get(trace.prefix_label(request))
        if source is not None:
            hints.append(Hint(f"turn-{i}", now, source, 500_000, request.client_id, i))
    return replace(trace, hints=tuple(hints))


def save_trace(trace: Trace, path: Path) -> None:
    extended = (
        trace.hints or trace.public_prefixes or any(r.client_id != "chat" for r in trace.requests)
    )
    data = {"version": 2 if extended else 1, **asdict(trace)}
    if not extended:
        del data["hints"]
        del data["public_prefixes"]
        for request in data["requests"]:
            del request["client_id"]
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_trace(path: Path) -> Trace:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") not in (1, 2):
        raise ValueError("expected KVCue trace version 1 or 2")
    if data["version"] == 1 and ("hints" in data or "public_prefixes" in data):
        raise ValueError("client hints and sharing require trace version 2")
    try:
        hints = tuple(Hint(**row) for row in data.get("hints", ()))
        return Trace(
            data["seed"],
            tuple(Request(**row) for row in data["requests"]),
            hints,
            tuple(data.get("public_prefixes", ())),
        )
    except (TypeError, KeyError) as exc:
        raise ValueError(f"invalid KVCue trace: {exc}") from exc
