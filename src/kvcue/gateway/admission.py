"""Online target selection and admission for direct reads. No future demand input."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    worker: str
    running: int
    waiting: int
    free: int  # reclaimable blocks excluding the ones needed for this prefix
    missing: int
    available: int
    alone_us: int
    sharing: int  # other transfers using the busiest link on this path

    @property
    def load(self) -> int:
        return self.running + self.waiting


@dataclass(frozen=True)
class Decision:
    index: int
    reason: str
    estimated_us: int


def choose(
    workers: list[Candidate],
    blocks: int,
    weights: dict[str, int],
    *,
    adaptive: bool,
    budget_us: int,
    recompute_us_per_block: int | None = None,
) -> Decision:
    """Rank live snapshots. The actual demand is routed separately by llm-d."""
    if not workers or blocks < 1:
        raise ValueError("expected workers and a complete KV block")
    peak = max(w.load for w in workers)
    longest = max(w.waiting for w in workers)
    shortest = min(w.waiting for w in workers)

    def score(i: int):
        w = workers[i]
        active = 1 - w.load / max(1, peak)
        queue = 1 - (w.waiting - shortest) / max(1, longest - shortest)
        locality = 1 - w.missing / blocks
        return (
            weights["active"] * active
            + weights.get("queue", 0) * queue
            + weights.get("prefix", 0) * locality
        )

    i = max(range(len(workers)), key=score)
    target = workers[i]
    cost = target.alone_us * (1 + target.sharing)
    reason = "transfer"
    if not target.missing:
        reason = "local"
    elif target.available != target.missing:
        reason = "unavailable"
    elif target.free < target.missing:
        reason = "worker_capacity"
    elif recompute_us_per_block is not None:
        # Compare link occupancy with the estimated prefill avoided. Demand
        # still follows its normal path if we decline speculative work.
        if cost >= budget_us:
            reason = "short_lead"
        elif cost >= target.missing * recompute_us_per_block:
            reason = "read_cost"
    elif adaptive:
        # Keep one more prefix of headroom for incoming demand. Prefer an
        # existing copy if serving there adds at most one active request.
        if target.waiting:
            reason = "queued"
        elif target.free - target.missing < blocks:
            reason = "headroom"
        elif any(not w.missing and not w.waiting and w.load <= target.load + 1 for w in workers):
            reason = "nearby_copy"
        elif target.sharing:
            reason = "link_busy"
        elif cost >= budget_us:
            reason = "short_lead"
    return Decision(i, reason, cost)
