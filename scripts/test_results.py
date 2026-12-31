"""Keep the archived trials usable without the original run directories."""

import csv
from collections import Counter

import results


def test_trial_coverage_and_counts():
    with results.DATA.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert Counter(row["study"] for row in rows) == {"shared": 24, "private": 18, "intent": 16}
    assert len({(r["study"], r["scenario"], r["seed"], r["arm"]) for r in rows}) == len(rows)
    assert sum(int(row["n"]) for row in rows) == 7104
    for row in rows:
        n = int(row["n"])
        assert int(row["routed_A"]) + int(row["routed_B"]) == n
        assert 0 <= int(row["within_150_ms"]) <= n
        assert 0 <= int(row["full_hits"]) <= n
        assert float(row["mean_ms"]) > 0
        assert 0 <= float(row["p50_ms"]) <= float(row["p95_ms"]) <= float(row["p99_ms"])
        if row["study"] == "shared":
            assert 0 <= int(row["host_prefetch_matches"]) <= int(row["host_prefetches"])
        else:
            assert 0 <= int(row["timely_matches"]) <= int(row["warmups_ready"])
            assert int(row["warmups_ready"]) <= int(row["warmups"]) <= n
            assert 0 <= int(row["warmup_full_hits"]) <= int(row["warmups"])


def test_summary_averages_per_seed_and_sums_counts():
    summary = results.summarize()
    uneven = summary.split("intent / uneven")[1].split("intent / both")[0]
    reactive = next(line for line in uneven.splitlines() if line.startswith("reactive"))
    assert reactive.split() == "reactive 3 91.08 90.67 106.77 129.78 288/288 216/288".split()
