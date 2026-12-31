"""Check intent and worker-local warm decisions without a serving stack."""

import pytest

from kvcue.serving.intent import IntentRouter

A, B = 0, 1
SPARE_B = (8, 0)


@pytest.mark.parametrize("arm", ["reactive", "intent", "selective"])
def test_primed_prefix_stays_on_idle_owner(arm):
    router = IntentRouter(arm)
    assert router.route(1, 23, 0, (0, 0)) == A


def test_intent_reserves_without_dispatch_and_rechecks_load():
    router = IntentRouter("intent")
    node, decision = router.hint(0, 5, "alice", 0, SPARE_B)
    assert (node, decision) == (B, "reserve")
    assert router.route(0, 5, 50, (0, 8)) == A


def test_unclaimed_intent_affects_other_demand_only_until_expiry():
    router = IntentRouter("intent")
    assert router.hint(1, 1, "alice", 10, (0, 0)) == (A, "reserve")
    # A has a cache advantage, but the pending arrival tips this close decision.
    assert router.route(2, 2, 509, (1, 0)) == B
    assert router.route(3, 2, 510, (1, 0)) == A


def test_claimed_intent_releases_its_reservation_immediately():
    router = IntentRouter("intent")
    router.hint(1, 1, "alice", 10, (0, 0))
    assert router.route(1, 1, 20, (1, 0)) == A
    assert router.route(2, 2, 21, (1, 0)) == A


def test_selective_warms_only_the_spare_worker():
    router = IntentRouter("selective")
    assert router.hint(0, 5, "alice", 0, SPARE_B) == (B, "dispatch")
    router.complete(5, B, 20, warm=True)
    assert router.route(0, 5, 50, SPARE_B) == B
    assert router.hint(1, 5, "bob", 60, SPARE_B) == (B, "resident")


def test_active_warms_respect_group_client_and_worker_limits():
    router = IntentRouter("selective")
    assert router.hint(0, 0, "alice", 0, SPARE_B) == (B, "dispatch")
    assert router.hint(1, 0, "bob", 1, SPARE_B) == (B, "capacity")
    assert router.hint(2, 1, "alice", 2, SPARE_B) == (B, "capacity")
    assert router.hint(3, 1, "bob", 3, SPARE_B) == (B, "dispatch")
    assert router.hint(4, 2, "carol", 4, SPARE_B) == (B, "capacity")
    router.complete(0, B, 10, warm=True)
    assert router.hint(5, 2, "alice", 11, SPARE_B) == (B, "dispatch")


def test_foreground_completion_also_prevents_redundant_warming():
    router = IntentRouter("selective")
    router.complete(5, B, 0)
    assert router.hint(1, 5, "bob", 50, SPARE_B)[1] != "dispatch"


@pytest.mark.parametrize("load", [(0, 0), (0, 8), (6, 0), (8, 5), (8, 8)])
def test_no_speculative_work_without_pressure_and_spare_capacity(load):
    router = IntentRouter("selective")
    assert router.hint(0, 2, "alice", 0, load)[1] != "dispatch"
