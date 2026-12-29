"""Aggregate completed requests separately from failures and unfinished work."""

from collections import Counter
from dataclasses import dataclass

from kvcue.contracts import Result, Trace


def percentile_rank(p: int, count: int) -> int:
    """One-based nearest rank, shared by the calculation and its explanation."""
    return (p * count + 99) // 100


def summarize(rows: list[Result]) -> dict:
    ok = [r for r in rows if r.status == "completed"]
    times = sorted(r.ttft_us for r in ok)
    return {
        "submitted": len(rows),
        "completed": len(ok),
        "outcomes": dict(Counter(r.status for r in rows)),
        "completed_by_worker": dict(Counter(r.worker for r in ok)),
        "ttft_us": {
            f"p{p}": times[percentile_rank(p, len(times)) - 1] if times else None
            for p in (50, 95, 99)
        },
        "prompt_tokens": sum(r.prompt_tokens for r in ok),
        "reused_local_tokens": sum(r.local_tokens for r in ok),
        "reused_external_tokens": sum(r.external_tokens for r in ok),
        "uncached_prompt_tokens": sum(
            r.prompt_tokens - r.local_tokens - r.external_tokens for r in ok
        ),
        "preemptions": sum(r.preemptions for r in rows),
    }


@dataclass
class PrefixStats:
    hits: int = 0
    repeats: int = 0
    repeat_hits: int = 0
    candidates: int = 0
    example: tuple[Result, Result] | None = None


def prefix_stats(trace: Trace, rows: list[Result]) -> PrefixStats:
    """Count observed reuse and flag misses with an earlier completion elsewhere."""
    stats = PrefixStats()
    # Keep the earliest finish per worker. Requests can finish out of arrival order.
    history: dict[str, dict[str, Result]] = {}
    for request, row in zip(trace.requests, rows, strict=True):
        if row.status != "completed":
            continue
        hit = row.local_tokens + row.external_tokens > 0
        stats.hits += hit
        if not request.prefix_tokens:
            continue
        group = history.setdefault(trace.prefix_label(request), {})
        if group:
            stats.repeats += 1
            stats.repeat_hits += hit
        if not hit:
            for worker, prior in group.items():
                if worker != row.worker and prior.arrival_us + prior.e2e_us <= row.arrival_us:
                    stats.candidates += 1
                    if stats.example is None:
                        stats.example = prior, row
                    break
        previous = group.get(row.worker)
        if previous is None or row.arrival_us + row.e2e_us < previous.arrival_us + previous.e2e_us:
            group[row.worker] = row
    return stats
