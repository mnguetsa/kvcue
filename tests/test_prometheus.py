"""The scrape format must stay bounded and omit all request identifiers."""

import pytest

from kvcue.prometheus import render_metrics


def test_stable_series_before_first_hint():
    empty = render_metrics("active", {})
    assert empty.count("# HELP ") == empty.count("# TYPE ") == 10
    rows = [line for line in empty.splitlines() if not line.startswith("#")]
    assert len(rows) == len(set(rows)) == 26
    assert all(float(row.split()[-1]) == 0 for row in rows)


def test_decisions_count_only_final_outcomes():
    text = render_metrics(
        "shadow",
        {
            "hints": 6,
            "residency_estimates": 2,
            "heuristic_checks": 2,
            "heuristic_evictions": 1,
            "short_history": 2,
            "queued": 4,
            "would_warm": 3,
            "handles": 8,
            "inflight": 1,
            "tenant_secret": 999999,
        },
    )
    lines = text.splitlines()
    assert 'kvcue_hints_total{mode="shadow"} 6' in lines
    assert 'kvcue_residency_estimates_total{mode="shadow"} 2' in lines
    assert 'kvcue_heuristic_checks_total{mode="shadow"} 2' in lines
    assert 'kvcue_heuristic_evictions_total{mode="shadow"} 1' in lines
    assert 'kvcue_heuristic_unavailable_total{mode="shadow"} 0' in lines
    assert 'kvcue_decisions_total{mode="shadow",decision="short_history"} 2' in lines
    assert 'kvcue_decisions_total{mode="shadow",decision="would_warm"} 3' in lines
    assert 'kvcue_decisions_total{mode="shadow",decision="busy"} 0' in lines
    assert 'kvcue_handles{mode="shadow"} 8' in lines
    assert 'kvcue_inflight{mode="shadow"} 1' in lines
    assert not any(key in text for key in ("queued", "dispatched", "tenant_secret", "999999"))
    assert text.endswith("\n")


def test_warm_counters_and_types():
    lines = render_metrics("smart", {"prepared_tokens": 8192, "warm_ms": 1250}).splitlines()
    assert 'kvcue_prepared_tokens_total{mode="smart"} 8192' in lines
    assert 'kvcue_warm_seconds_total{mode="smart"} 1.25' in lines
    for name in ("decisions_total", "hints_total", "prepared_tokens_total", "warm_seconds_total"):
        assert f"# TYPE kvcue_{name} counter" in lines
    for name in ("handles", "inflight"):
        assert f"# TYPE kvcue_{name} gauge" in lines


def test_rejects_untrusted_labels_and_values():
    with pytest.raises(ValueError):
        render_metrics('off",tenant="secret', {})
    with pytest.raises(ValueError):
        render_metrics("off", {"hints": -1})
