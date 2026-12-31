"""Matched open-loop inputs for the pinned, aggregated two-GPU experiment."""

from dataclasses import asdict, dataclass
from random import Random

from kvcue.contracts import Request
from kvcue.experiments.prefix_workload import predict

MODEL = "Qwen/Qwen3-0.6B"
CACHE_MODEL = "/tmp/qwen3-0.6b"  # Pinned engine path inside the serving container.
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
CHUNK = 256
KV_BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2  # K and V, layers, KV heads, head dim, BF16
ARMS = ("local", "shared", "server", "client")
SCENARIOS = ("cross-client", "busy-owner")
CLIENTS = 8


@dataclass(frozen=True)
class Plan:
    requests: int = 160
    prefix_tokens: int = 512
    pair_gap_ms: int = 100
    lead_ms: int = 100
    slo_ms: int = 150
    rate_mib_s: int = 256
    burst_mib: int = 320
    slots: int = 2
    publish_ms: int = 2000

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in vars(self).values()):
            raise ValueError("all serving settings must be positive integers")
        if self.prefix_tokens % CHUNK or self.prefix_tokens > 2048:
            raise ValueError("prefix must be 1–8 whole LMCache chunks")
        if self.lead_ms >= 500 or self.slots > 8:
            raise ValueError("lead must be below the 500 ms TTL and slots at most 8")
        if self.requests > 10000:
            raise ValueError("use at most 10,000 requests per run")


def tokens(seed: int, role: str, index: int, length: int) -> list[int]:
    """Synthetic ordinary vocabulary IDs. Never round-trip through a text tokenizer."""
    rng = Random(f"kvcue-v1/{seed}/{role}/{index}")
    return [rng.randrange(1000, 30000) for _ in range(length)]


def schedule(plan: Plan, seed: int, scenario: str) -> dict:
    if scenario not in SCENARIOS or not 0 <= seed < 2**63:
        raise ValueError("invalid scenario or seed")
    rng = Random(seed)
    busy = scenario == "busy-owner"
    # All prefixes are public. For the busy case, each client owns its prior
    # computation. For cross-client reuse, a separate publisher primes all keys.
    groups = CLIENTS * 2 if busy else CLIENTS
    owners = [f"client-{i % CLIENTS}" if busy else "publisher" for i in range(groups)]
    previous = {}
    demand = []
    hints = []
    for i in range(plan.requests):
        client = i % CLIENTS
        group = client + CLIENTS * rng.randrange(2) if busy else rng.randrange(groups)
        if client in previous and rng.random() < 0.6:
            group = previous[client]
        previous[client] = group
        at = plan.lead_ms + 100 + (i // 2) * plan.pair_gap_ms
        req = Request(at * 1000, group, plan.prefix_tokens, 16, 8, f"client-{client}")
        demand.append(req)
        # Exogenous client observations. No suffix or future route is exposed.
        if i % 7 != 6:
            lead = 1 if i % 11 == 10 else plan.lead_ms
            hints.append(dict(at_ms=at - lead, group=group, client=req.client_id, link=i))
        if i % 12 == 5:
            # Abandon in flight. A submitted MP warm cannot be recalled.
            hints.append(
                dict(
                    at_ms=at - 50,
                    group=(group + 1) % groups,
                    client=f"drop-{i}",
                    link=None,
                    cancel_ms=at - 30,
                )
            )
    # predict only schedules timers from prior arrivals. link is joined offline.
    forecasts = [
        dict(
            at_ms=h.arrival_us / 1000,
            group=demand[h.source_id].prefix_group,
            client=h.client_id,
            link=h.request_id,
        )
        for h in predict(tuple(demand))
    ]
    pressure = (
        [
            dict(at_ms=t, index=j * 12 + i)
            for j, t in enumerate(range(0, demand[-1].arrival_us // 1000, 800))
            for i in range(12)
        ]
        if busy
        else []
    )
    return dict(
        schema=1,
        seed=seed,
        scenario=scenario,
        model=MODEL,
        revision=REVISION,
        settings=asdict(plan),
        publishers=owners,
        demand=[asdict(r) for r in demand],
        pressure=pressure,
        client=sorted(hints, key=lambda h: h["at_ms"]),
        server=forecasts,
    )
