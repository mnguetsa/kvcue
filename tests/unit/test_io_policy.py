"""Online I/O policy boundaries and invariants."""

from dataclasses import replace

import pytest

from kvcue.adapters.blis_policy import PolicyBridge
from kvcue.cache.shared import Key, SharedCache
from kvcue.experiments.policy_study import PolicyPlan
from kvcue.gateway.io_policy import MIB, IOPolicy, SpeculativeBudget

POLICY = IOPolicy(True, "adaptive", 1000, rate_mib_s=1, burst_mib=2)


def test_demand_prices_both_links_and_declines_ties():
    assert POLICY.decide(2, 900, 0, 100, 0) == dict(fetch=True, fetch_us=1000, recompute_us=2000)
    assert POLICY.decide(2, 900, 1, 100, 1) == dict(fetch=False, fetch_us=2000, recompute_us=2000)
    assert not POLICY.decide(2, 900, 2, 100, 0)["fetch"]
    assert replace(POLICY, demand="fetch").decide(2, 900, 20, 100, 0)["fetch"]
    assert not replace(POLICY, demand="recompute").decide(2, 1, 0, 1, 0)["fetch"]
    with pytest.raises(ValueError):
        POLICY.decide(0, 10, 0, 10, 0)


def test_projected_prices_remaining_service_and_caps_queue_overlap():
    policy = replace(POLICY, demand="projected")
    event = dict(blocks=2, read_us=900, readers=2, stage_us=100, staging=0)
    assert not POLICY.evaluate(event)["fetch"]
    assert policy.evaluate(dict(event, projected_us=1500, queued_tokens=0))["fetch"]
    assert policy.evaluate(dict(event, projected_us=2400, queued_tokens=8)) == dict(
        fetch=True, fetch_us=1900, recompute_us=2000, overlap_us=500
    )
    assert policy.evaluate(dict(event, projected_us=4000, queued_tokens=320)) == dict(
        fetch=False, fetch_us=2000, recompute_us=2000, overlap_us=2000
    )
    assert policy.evaluate(dict(event, projected_us=1001, queued_tokens=320))["fetch_us"] == 0


@pytest.mark.parametrize("duration,queued", [(None, 0), (1, None), (0, 0), (1, -1)])
def test_projected_requires_a_valid_snapshot(duration, queued):
    with pytest.raises(ValueError, match="live snapshot"):
        replace(POLICY, demand="projected").decide(
            1, 900, 2, 100, 0, projected_us=duration, queued_tokens=queued
        )


def test_budget_shares_credit_preserves_fractions_and_never_partially_charges():
    bucket = SpeculativeBudget(POLICY)
    assert bucket.reserve(0, MIB)
    assert not bucket.reserve(0, MIB + 1)
    assert bucket.reserve(0, MIB)
    for t in (1, 2, 100_000, 499_999):
        assert not bucket.reserve(t, MIB // 2)
    assert bucket.reserve(500_000, MIB // 2)
    assert not bucket.reserve(500_000, 1)
    assert not bucket.reserve(20_000_000, 2 * MIB + 1)
    assert bucket.reserve(20_000_000, 2 * MIB)
    assert bucket.spent == 4 * MIB + MIB // 2
    with pytest.raises(ValueError):
        bucket.reserve(0, MIB)
    unlimited = SpeculativeBudget(replace(POLICY, rate_mib_s=None))
    assert unlimited.reserve(0, 50 * MIB)


def test_write_check_uses_complete_keys_and_does_not_refresh_or_publish(tmp_path):
    store = SharedCache(20)
    a, b, c = (Key("model", "root", s) for s in ("a", "b", "c"))
    assert store.publish([a, b], 10, "one") == 20
    bridge = PolicyBridge(POLICY)
    event = dict(
        op="write_check",
        keys=["a", "c"],
        block_bytes=10,
        worker="two",
        request="r",
        model="model",
        root="root",
        now_us=10,
    )
    assert bridge.handle(event, store) == {"skip": [True, False]}
    assert bridge.handle({**event, "model": "other"}, store) == {"skip": [False, False]}
    assert not store.contains(c)
    assert store.publish([c], 10, "two") == 10
    assert not store.contains(a)
    assert bridge.handle(event, store) == {"skip": [False, True]}
    summary = bridge.finish(tmp_path, 0)
    assert (summary["checked_bytes"], summary["skipped_bytes"]) == (60, 20)
    with pytest.raises(ValueError, match="charges"):
        bridge.finish(tmp_path, 10)


@pytest.mark.parametrize(
    "changes",
    [
        {"requests": 0},
        {"seeds": ()},
        {"seeds": (1, 1)},
        {"tokens": 513},
        {"spacing": 0},
        {"device": "unknown"},
        {"profile": "other"},
        {"burst_mib": -1},
        {"rate_mib_s": 0},
    ],
)
def test_bad_plan(changes):
    with pytest.raises(ValueError):
        PolicyPlan(**changes)


def test_matched_caps_and_write_controls():
    plan = PolicyPlan()
    policies = {a.name: plan.policy(a, 777) for a in plan.arms()}
    assert len(policies) == 17 and policies["local"] is None
    for suffix in ("", "-adaptive", "-recompute"):
        assert policies["client" + suffix] == policies["server" + suffix]
        assert policies["client" + suffix].rate_mib_s == 256
        assert policies["shared" + suffix].rate_mib_s is None
    for name in ("shared", "client", "server", "client-open", "server-open"):
        assert policies["raw-" + name] == replace(policies[name], filter_writes=False)
    assert policies["client-open"].rate_mib_s is None
    assert all(arm.signal == "none" for arm in PolicyPlan(demand_only=True).arms())
    extra = {a.name for a in PolicyPlan(projected=True).arms()} - policies.keys()
    assert extra == {"shared-projected", "client-projected", "server-projected"}
