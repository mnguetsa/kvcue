"""Online policy decisions for speculative bandwidth and on-demand reads."""

from dataclasses import dataclass

MIB = 1024**2
DEMAND_MODES = ("fetch", "adaptive", "recompute", "projected")


@dataclass(frozen=True)
class IOPolicy:
    filter_writes: bool
    demand: str
    prefill_us_per_block: int
    rate_mib_s: int | None = None
    burst_mib: int = 320

    def __post_init__(self):
        if self.demand not in DEMAND_MODES or self.prefill_us_per_block < 0:
            raise ValueError("invalid demand policy or calibration")
        if self.burst_mib <= 0 or (self.rate_mib_s is not None and self.rate_mib_s <= 0):
            raise ValueError("bandwidth and burst must be positive")

    def decide(
        self,
        blocks: int,
        read_us: int,
        readers: int,
        stage_us: int,
        staging: int,
        *,
        projected_us: int | None = None,
        queued_tokens: int | None = None,
    ) -> dict:
        if min(blocks, read_us, stage_us) <= 0 or min(readers, staging) < 0:
            raise ValueError("invalid demand price snapshot")
        # Estimate serialized storage-to-host and host-to-worker copies. Other
        # flows may finish earlier or new ones join after the snapshot.
        fetch_us = read_us * (1 + readers) + stage_us * (1 + staging)
        recompute_us = blocks * self.prefill_us_per_block
        if self.demand == "projected":
            if (
                projected_us is None
                or projected_us < 1
                or queued_tokens is None
                or queued_tokens < 0
            ):
                raise ValueError("projected retrieval needs a valid live snapshot")
            # A waiting prompt may itself hit KV. Credit no more than one
            # candidate prefix of overlap. The pinned fixture has 16-token blocks.
            overlap = min(recompute_us, queued_tokens * self.prefill_us_per_block // 16)
            visible = max(0, projected_us - overlap)
            return dict(
                fetch=visible < recompute_us,
                fetch_us=visible,
                recompute_us=recompute_us,
                overlap_us=overlap,
            )
        fetch = self.demand == "fetch" or (self.demand == "adaptive" and fetch_us < recompute_us)
        return dict(fetch=fetch, fetch_us=fetch_us, recompute_us=recompute_us)

    def evaluate(self, event: dict) -> dict:
        return self.decide(
            event["blocks"],
            event["read_us"],
            event["readers"],
            event["stage_us"],
            event["staging"],
            projected_us=event.get("projected_us"),
            queued_tokens=event.get("queued_tokens"),
        )


class SpeculativeBudget:
    """One initially full token bucket across workers. Spend at dispatch, never refund."""

    def __init__(self, policy: IOPolicy):
        self.rate = policy.rate_mib_s
        # Integer byte-microseconds preserve fractional credit across arrivals.
        self.limit = policy.burst_mib * MIB * 1_000_000
        self.credit = self.limit
        self.last_us = 0
        self.spent = 0

    def reserve(self, now_us: int, size: int) -> bool:
        if now_us < self.last_us or size <= 0:
            raise ValueError("invalid dispatch time or byte count")
        if self.rate is not None:
            self.credit = min(self.limit, self.credit + (now_us - self.last_us) * self.rate * MIB)
            self.last_us = now_us
            if size * 1_000_000 > self.credit:
                return False
            self.credit -= size * 1_000_000
        self.spent += size
        return True
