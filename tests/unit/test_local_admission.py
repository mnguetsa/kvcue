"""Exercise worker-local warm-up admission with deterministic millisecond timestamps."""

import pytest

from kvcue.serving.adaptive import LocalAdmission


def decide(gate, key, client, now_ms, **load):
    idle = dict(age_ms=0, running=0, waiting=0, pinned=0, outstanding=0)
    return gate.decide(key, client, now_ms, **(idle | load))


def test_stale_idle_observation_does_not_spend_a_slot():
    gate = LocalAdmission(slots=1)
    assert decide(gate, 1, "a", 1000, age_ms=351) == "stale"
    assert decide(gate, 1, "a", 1010, age_ms=350) == "dispatch"


def test_duplicate_window_starts_at_completion_and_expires_at_500_ms():
    gate = LocalAdmission()
    assert decide(gate, 1, "a", 0) == "dispatch"
    assert decide(gate, 1, "b", 600) == "recent"
    gate.finish(1, 620, completed=True)
    assert decide(gate, 1, "b", 1119) == "recent"
    assert decide(gate, 1, "b", 1120) == "dispatch"


def test_observed_demand_refreshes_only_its_own_prefix():
    gate = LocalAdmission()
    gate.observe(1, 100)
    gate.observe(2, 100)
    gate.observe(1, 500)
    assert decide(gate, 2, "a", 600) == "dispatch"
    assert decide(gate, 1, "b", 999) == "recent"
    assert decide(gate, 1, "b", 1000) == "dispatch"


def test_per_client_and_global_slots_release_on_failure_without_marking_ready():
    gate = LocalAdmission()
    assert decide(gate, 1, "a", 0) == "dispatch"
    assert decide(gate, 2, "a", 1) == "capacity"
    assert decide(gate, 2, "b", 2) == "dispatch"
    assert decide(gate, 3, "c", 3) == "capacity"
    gate.finish(1, 4, completed=False)
    assert decide(gate, 1, "a", 4) == "dispatch"


@pytest.mark.parametrize(
    ("load", "reason"),
    [
        ({"waiting": 1}, "busy"),
        ({"running": 6}, "busy"),
        ({"pinned": 6}, "busy"),
        ({"outstanding": 13}, "cluster_busy"),
    ],
)
def test_in_flight_warmup_counts_against_worker_and_cluster_headroom(load, reason):
    gate = LocalAdmission()
    assert decide(gate, 1, "a", 0) == "dispatch"
    assert decide(gate, 2, "b", 1, **load) == reason
    # Running and pinned can refer to the same requests. Keep one slot per worker.
    assert decide(gate, 2, "b", 2, running=5, pinned=5, outstanding=12) == "dispatch"
