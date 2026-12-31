"""Open-loop load sweep with fixed arrival schedules and worker-local KV only."""

import os
from dataclasses import replace
from pathlib import Path

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import Routing
from kvcue.contracts import Hint, Request, Trace
from kvcue.experiments.workload import generate

PRESSURE = ("pressure-a", "pressure-b")
LEAD_US = 100_000
SHAPES = ("balanced", "uneven")
POLICIES = ("cache-aware", "load-queue")
# Independent calibration on seed 101. Use the same offered rate under
# both placements, even when the resulting engine busy shares differ.
LEVELS = tuple((n, False) for n in (2100, 700, 416, 280, 170, 125, 70, 55)) + ((125, True),)


def conditions(replicate: bool):
    """Keep the confirmatory subset separate from the exploratory sweep."""
    if replicate:
        return ("cache-aware",), ((280, False), (125, False), (70, False))
    return POLICIES, LEVELS


def workload(seed: int, count: int, gap_us: int, shape: str, burst: bool = False) -> Trace:
    if shape not in SHAPES or gap_us < 1:
        raise ValueError("invalid pressure pattern or spacing")
    # Two short primers bind distinct background sessions. No application
    # request or warm-up carries a session ID.
    rows = [Request(1000 + k * 100, 100 + k, 0, 32, 1, c) for k, c in enumerate(PRESSURE)]
    foreground = []
    for i, original in enumerate(generate(seed, count).requests):
        at = 200_000 + round(original.arrival_us * gap_us / 25_000)
        if i % 2 == 0:
            bg = PRESSURE[0 if shape == "uneven" else (i // 2) % 2]
            if i % 24 == 0:
                start = at
            pressure_at = start + (i // 2 % 12) * 30_000 if burst else at
            rows.append(Request(pressure_at, 100, 0, 32, 48, bg))
        foreground.append(replace(original, arrival_us=at, client_id=f"client-{i % 8}"))
    rows.extend(foreground)
    rows.sort(key=lambda r: r.arrival_us)
    trace = Trace(seed, tuple(rows), public_prefixes=tuple(range(8)))
    hints = []
    known = {}
    prior = 0
    turn = 0
    for i, req in enumerate(rows):
        if req.client_id in PRESSURE:
            continue
        turn += 1
        # Reserve one in seven foreground turns as a fixed unhinted cohort.
        if turn % 7 == 0:
            continue
        now = req.arrival_us - LEAD_US
        while prior < i and rows[prior].arrival_us < now:
            prev = rows[prior]
            if prev.prefix_tokens:
                known[trace.prefix_label(prev)] = prior
            prior += 1
        source = known.get(trace.prefix_label(req))
        if source is not None:
            hints.append(Hint(f"turn-{i}", now, source, 500_000, req.client_id, i))
    return replace(trace, hints=tuple(hints))


def backend(hints: bool, policy: str = "cache-aware") -> BlisBackend:
    return BlisBackend(
        Path(os.getenv("KVCUE_BLIS", ".tools/blis")),
        Path("configs/blis"),
        2,
        prefetch=hints,
        routing=Routing(policy, affinity_clients=PRESSURE),
    )
