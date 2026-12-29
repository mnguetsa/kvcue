"""Aggregate completed requests separately from failures and unfinished work."""

from collections import Counter

from kvcue.contracts import Result


def summarize(rows: list[Result]) -> dict:
    ok = [r for r in rows if r.status == "completed"]
    times = sorted(r.ttft_us for r in ok)
    return {
        "submitted": len(rows),
        "completed": len(ok),
        "outcomes": dict(Counter(r.status for r in rows)),
        "completed_by_worker": dict(Counter(r.worker for r in ok)),
        "ttft_us": {
            f"p{p}": times[(p * len(times) - 1) // 100] if times else None for p in (50, 95, 99)
        },
        "prompt_tokens": sum(r.prompt_tokens for r in ok),
        "reused_local_tokens": sum(r.local_tokens for r in ok),
        "reused_external_tokens": sum(r.external_tokens for r in ok),
        "uncached_prompt_tokens": sum(
            r.prompt_tokens - r.local_tokens - r.external_tokens for r in ok
        ),
        "preemptions": sum(r.preemptions for r in rows),
    }
