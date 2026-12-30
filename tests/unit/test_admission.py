"""Online transfer admission never receives the actual future request or deadline."""

from dataclasses import replace
from pathlib import Path

import pytest

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import POLICIES
from kvcue.gateway.admission import Candidate, choose

EMPTY = Candidate("target", 0, 0, 100, 16, 16, 6000, 0)
CACHED = Candidate("source", 0, 0, 84, 0, 0, 0, 0)


def decide(*workers, adaptive=True, budget=99000):
    return choose(list(workers), 16, POLICIES["cache-aware"], adaptive=adaptive, budget_us=budget)


def test_select_existing_copy_or_avoid_overloaded_holder():
    assert decide(EMPTY, CACHED).reason == "local"
    busy = replace(CACHED, running=8, waiting=4)
    d = decide(busy, EMPTY)
    assert d.index == 1 and d.reason == "transfer" and d.estimated_us == 6000
    assert decide(replace(CACHED, running=1), EMPTY).reason == "nearby_copy"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"missing": 0, "available": 0}, "local"),
        ({"available": 15}, "unavailable"),
        ({"free": 15}, "worker_capacity"),
    ],
)
def test_both_policies_enforce_basic_safety(changes, reason):
    for adaptive in (False, True):
        assert decide(replace(EMPTY, **changes), adaptive=adaptive).reason == reason


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"waiting": 1}, "queued"),
        ({"free": 31}, "headroom"),
        ({"sharing": 1}, "link_busy"),
        ({"alone_us": 99000}, "short_lead"),
    ],
)
def test_only_adaptive_applies_opportunity_cost_checks(changes, reason):
    worker = replace(EMPTY, **changes)
    assert decide(worker).reason == reason
    assert decide(worker, adaptive=False).reason == "transfer"


def test_invalid_mode_or_missing_storage_fails_before_replay():
    with pytest.raises(ValueError, match="require"):
        BlisBackend(Path("unused"), Path("."), 2, prefetch=True, preparation="transfer")
    with pytest.raises(ValueError, match="unknown preparation"):
        BlisBackend(Path("unused"), Path("."), 2, preparation="unknown")


def test_cost_check_uses_missing_blocks_link_competition_and_expected_lead():
    def gate(worker, budget=99000):
        return choose(
            [worker],
            16,
            POLICIES["cache-aware"],
            adaptive=False,
            budget_us=budget,
            recompute_us_per_block=500,
        )

    assert gate(EMPTY).reason == "transfer"
    assert gate(replace(EMPTY, sharing=1)).reason == "read_cost"
    assert gate(replace(EMPTY, missing=12, available=12)).reason == "read_cost"
    assert gate(EMPTY, 6000).reason == "short_lead"
    assert gate(CACHED).reason == "local"
    assert gate(replace(EMPTY, available=15)).reason == "unavailable"
    assert gate(replace(EMPTY, free=15)).reason == "worker_capacity"
