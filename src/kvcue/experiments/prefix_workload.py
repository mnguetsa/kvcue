"""Multi-client workloads and a prediction baseline built from past arrivals only."""

from bisect import bisect_left
from dataclasses import replace
from random import Random

from kvcue.contracts import Hint, Request, Trace
from kvcue.experiments.workload import generate

CLIENTS = 8
LEAD_MS = 100
TTL_US = 500_000
PROFILES = ("mixed", "private", "public", "sticky", "jitter", "wrong", "abandon", "combined")


def workload(seed: int, count: int, tokens: int, spacing: int, profile: str = "mixed") -> Trace:
    """Preserve offered load, suffixes and output lengths across prefix treatments."""
    if profile not in PROFILES or spacing < 1 or tokens < 1:
        raise ValueError("invalid prefix workload")
    shared = {"private": 0, "public": 16}.get(profile, 8)
    repeat = Random(f"repeat-{seed}")
    requests = []
    for i, req in enumerate(generate(seed, count).requests):
        group = req.prefix_group
        if profile == "sticky" and i >= CLIENTS and repeat.random() < 0.75:
            group = requests[i - CLIENTS].prefix_group
        requests.append(
            replace(
                req,
                prefix_group=group,
                prefix_tokens=tokens,
                client_id=f"client-{i % CLIENTS}",
                arrival_us=req.arrival_us * spacing,
            )
        )
    trace = Trace(seed, tuple(requests), public_prefixes=tuple(range(shared)))
    return replace(trace, hints=_client_hints(trace, profile))


def _client_hints(trace: Trace, profile: str) -> tuple[Hint, ...]:
    timing = Random(f"lead-{trace.seed}")
    errors = Random(f"wrong-{trace.seed}")
    offers = []
    for i, req in enumerate(trace.requests):
        lead = (
            timing.choice((25, 50, 100, 200, 400)) if profile in ("jitter", "combined") else LEAD_MS
        )
        offers.append((req.arrival_us - 1000 * lead, i))

    # Process in signal order. Variable lead can reverse the order of offers.
    known = {}
    hints = []
    prior = 0
    for now, i in sorted(offers):
        while prior < len(trace.requests) and trace.requests[prior].arrival_us < now:
            known[trace.prefix_label(trace.requests[prior])] = prior
            prior += 1
        req = trace.requests[i]
        source = known.get(trace.prefix_label(req))
        if source is None:
            continue
        if profile in ("wrong", "combined") and errors.random() < 0.25:
            # Stay within the same sharing scope, including the private client ID.
            options = [
                j
                for j in known.values()
                if j != source
                and (trace.requests[j].prefix_group in trace.public_prefixes)
                == (req.prefix_group in trace.public_prefixes)
                and (
                    req.prefix_group in trace.public_prefixes
                    or trace.requests[j].client_id == req.client_id
                )
            ]
            if options:
                source = errors.choice(options)
        hints.append(Hint(f"turn-{i}", now, source, TTL_US, req.client_id, i))

    if profile in ("abandon", "combined"):
        # Sample independent turns. Cloning an active hint would only test
        # duplicate suppression. Never remove or retime measured demand.
        rng = Random(f"abandon-{trace.seed}")
        arrivals = [r.arrival_us for r in trace.requests]
        for i in range(len(hints) // 4):
            now = rng.randint(arrivals[0] + 1, arrivals[-1])
            source = rng.randrange(bisect_left(arrivals, now))
            hints.append(
                Hint(
                    f"cancel-{i}",
                    now,
                    source,
                    TTL_US,
                    trace.requests[source].client_id,
                    cancel_us=now + 60_000,
                )
            )
    return tuple(sorted(hints, key=lambda h: h.arrival_us))


def predict(requests: tuple[Request, ...]) -> tuple[Hint, ...]:
    """Predict the last prefix at a smoothed per-client return interval minus 100 ms."""
    last = {}
    gaps = {}
    timers = {}
    issued = {}
    hints = []
    for i, req in enumerate(requests):
        client, now = req.client_id, req.arrival_us
        # A new request supersedes a timer that has not fired. Once issued,
        # only reconciliation at demand may attach the actual request ID.
        for key, hint in list(timers.items()):
            if hint.arrival_us < now:
                issued[key] = len(hints)
                hints.append(timers.pop(key))
        timers.pop(client, None)
        if client in issued:
            index = issued.pop(client)
            hints[index] = replace(hints[index], request_id=i)
        if client in last:
            gap = now - last[client]
            gaps[client] = (gaps.get(client, gap) + gap) // 2
            at = now + max(1, gaps[client] - LEAD_MS * 1000)
            timers[client] = Hint(f"forecast-{i}", at, i, TTL_US, client)
        last[client] = now
    return tuple(sorted(hints, key=lambda h: h.arrival_us))
