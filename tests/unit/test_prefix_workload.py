"""Pre-submission information, signal scope and fixed resource budgets."""

from dataclasses import replace

import pytest

from kvcue.contracts import Request
from kvcue.experiments.prefix_study import LIMITS, PrefixPlan
from kvcue.experiments.prefix_workload import PROFILES, predict, workload
from kvcue.experiments.workload import generate_clients
from kvcue.gateway.signals import replay


@pytest.mark.parametrize(
    "changes",
    [
        {"seeds": (42, 42)},
        {"lengths": (1023,)},
        {"lengths": (2064,)},
        {"lengths": ()},
        {"profiles": ("other",)},
        {"requests": 0},
        {"spacings": (0,)},
        {"shared_mib": -1},
    ],
)
def test_bad_plan(changes):
    with pytest.raises(ValueError):
        PrefixPlan(**changes)


def test_length_changes_neither_traffic_nor_gating():
    short = workload(42, 400, 256, 1)
    assert short == generate_clients(42, 400, 8)
    long = workload(42, 400, 2048, 1)
    assert (
        replace(long, requests=tuple(replace(r, prefix_tokens=256) for r in long.requests)) == short
    )
    assert all(t.prefix is None for t in replay(long).tickets.values())

    def reservations(trace):
        return [t.prefix is not None for t in replay(trace, LIMITS).tickets.values()]

    assert reservations(long) == reservations(short)
    assert any(reservations(long))


@pytest.mark.parametrize("profile", PROFILES)
def test_scope_and_time(profile):
    t = workload(42, 400, 2048, 6, profile)
    assert t == workload(42, 400, 2048, 6, profile)
    for h in t.hints:
        r = t.requests[h.source_id]
        assert r.arrival_us < h.arrival_us
        assert r.client_id == h.client_id or r.prefix_group in t.public_prefixes
        if h.request_id is not None:
            demand = t.requests[h.request_id]
            assert h.client_id == demand.client_id and h.arrival_us < demand.arrival_us
            assert (r.prefix_group in t.public_prefixes) == (
                demand.prefix_group in t.public_prefixes
            )
            if profile not in ("wrong", "combined"):
                assert t.prefix_label(r) == t.prefix_label(demand)
    if profile in ("wrong", "combined"):
        assert any(
            t.requests[h.source_id].prefix_group != t.requests[h.request_id].prefix_group
            for h in t.hints
            if h.request_id is not None
        )
    if profile in ("abandon", "combined"):
        assert any(x.reason == "cancelled" for x in replay(t, LIMITS).tickets.values())


def test_independent_signal_disruptions_preserve_demand():
    t = workload(45, 200, 1024, 6)
    for profile in ("jitter", "wrong", "abandon", "combined"):
        alt = workload(45, 200, 1024, 6, profile)
        assert alt.requests == t.requests
        assert predict(t.requests) == predict(alt.requests)
    abandoned = workload(45, 200, 1024, 6, "abandon")
    assert tuple(h for h in abandoned.hints if h.cancel_us is None) == t.hints
    assert sum(h.cancel_us is not None for h in abandoned.hints) == len(t.hints) // 4
    jitter = workload(45, 200, 1024, 6, "jitter")
    assert {t.requests[h.request_id].arrival_us - h.arrival_us for h in jitter.hints} == {
        25_000,
        50_000,
        100_000,
        200_000,
        400_000,
    }


def test_server_uses_past_client_gaps_and_last_prefix_only():
    def req(now, group, client="a"):
        return Request(now, group, 256, 32, 8, client)

    first = (req(1000, 1), req(301000, 2), req(505000, 2, "b"))
    # After the first 300 ms gap a timer fires 100 ms before the predicted return.
    (open_hint,) = predict(first)
    assert open_hint.arrival_us == 501000 and open_hint.source_id == 1
    assert open_hint.request_id is None
    for later in (req(580000, 6), req(680000, 1)):
        (linked,) = predict((*first, later))
        assert linked == replace(open_hint, request_id=3)
    # A surprise early return supersedes a pending forecast.
    assert predict((*first[:2], req(450000, 3))) == ()
