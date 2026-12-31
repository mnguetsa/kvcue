"""Prometheus text format 0.0.4 for one controller across all tenants."""

from collections.abc import Mapping

# Only final outcomes belong here. Queued and dispatched are intermediate states.
_DECISIONS = (
    "off",
    "ignored_event",
    "unknown",
    "short_history",
    "unknown_residency",
    "resident_or_short",
    "too_late",
    "duplicate",
    "capacity",
    "rate_limited",
    "busy",
    "too_late_after_check",
    "would_warm",
    "completed",
    "cancelled",
    "timeout",
    "backend_error",
)


def render_metrics(mode: str, counters: Mapping[str, int]) -> str:
    """Expose a fixed set of series, including zeroes before the first hint."""
    if mode not in ("off", "shadow", "smart", "active"):
        raise ValueError("Invalid mode")

    def count(key: str) -> int:
        value = counters.get(key, 0)
        if type(value) is not int or value < 0:
            raise ValueError("Invalid metric value")
        return value

    labels = f'mode="{mode}"'
    lines = [
        "# HELP kvcue_decisions_total Final hint outcomes after any worker checks and warm-up.",
        "# TYPE kvcue_decisions_total counter",
    ]
    for decision in _DECISIONS:
        lines.append(f'kvcue_decisions_total{{{labels},decision="{decision}"}} {count(decision)}')

    def scalar(name: str, kind: str, description: str, value: float) -> None:
        lines.append(f"# HELP kvcue_{name} {description}")
        lines.append(f"# TYPE kvcue_{name} {kind}")
        lines.append(f"kvcue_{name}{{{labels}}} {value}")

    scalar("hints_total", "counter", "Valid hints received.", count("hints"))
    scalar(
        "residency_estimates_total",
        "counter",
        "Hints with at least one usable event-based cache estimate.",
        count("residency_estimates"),
    )
    for key, help_text in (
        ("heuristic_checks", "Hints that reached the cache turnover check."),
        ("heuristic_unavailable", "Turnover checks without comparable metrics."),
        ("heuristic_evictions", "Turnover checks indicating likely eviction."),
    ):
        scalar(f"{key}_total", "counter", help_text, count(key))
    scalar(
        "prepared_tokens_total",
        "counter",
        "Tokens in completed warm-ups.",
        count("prepared_tokens"),
    )
    scalar(
        "warm_seconds_total",
        "counter",
        "Seconds spent on completed warm-ups.",
        count("warm_ms") / 1000,
    )
    scalar("handles", "gauge", "Currently registered prefix handles.", count("handles"))
    scalar("inflight", "gauge", "Current hint checks and warm-ups.", count("inflight"))
    return "\n".join(lines) + "\n"
