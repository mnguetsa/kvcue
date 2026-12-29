"""Client identity, bounded admission and asynchronous deadlines on a virtual clock."""

import json
from dataclasses import replace

import pytest

from kvcue.contracts import Hint, Request, Trace
from kvcue.experiments.workload import generate, generate_clients, load_trace, save_trace
from kvcue.gateway.signals import Gateway, Limits, replay

SOURCE = Request(10, 3, 256, 32, 8, "writer")
FINAL = replace(SOURCE, arrival_us=500_000, client_id="reader")
SIGNAL = Hint("next", 100_000, 0, 500_000, "reader", 1)


def test_v1_is_stable_and_v2_round_trips(tmp_path):
    path = tmp_path / "trace.json"
    base = generate(42, 100)
    save_trace(base, path)
    assert load_trace(path) == base
    assert json.loads(path.read_text())["version"] == 1
    assert "client_id" not in path.read_text()
    trace = generate_clients(42, 100, 4)
    save_trace(trace, path)
    assert load_trace(path) == trace == generate_clients(42, 100, 4)
    assert json.loads(path.read_text())["version"] == 2
    assert len({h.client_id for h in trace.hints}) == 4
    assert [r.arrival_us for r in trace.requests] == [r.arrival_us for r in base.requests]
    for hint in trace.hints:
        source, demand = trace.requests[hint.source_id], trace.requests[hint.request_id]
        assert source.arrival_us < hint.arrival_us == demand.arrival_us - 100_000
        assert demand.client_id == hint.client_id
        assert trace.prefix_label(source) == trace.prefix_label(demand)
        if source.client_id != hint.client_id:
            assert source.prefix_group in trace.public_prefixes


def test_only_allowlisted_groups_share_tokens_or_handles():
    private = Trace(1, (SOURCE, FINAL), (SIGNAL,))
    assert private.prefix_label(SOURCE) != private.prefix_label(FINAL)
    assert not replay(private).warmups(2)
    public = replace(private, public_prefixes=(3,))
    assert public.prefix_label(SOURCE) == public.prefix_label(FINAL)
    job = replay(public).warmups(2)[2]
    assert job.request == Request(101_000, 3, 256, 1, 1, "reader")
    assert job.deadline_us == FINAL.arrival_us


def test_admission_deduplicates_and_isolates_cancellation():
    g = Gateway(public_prefixes=(3, 8))
    g.submit(0, SOURCE)
    g.submit(1, replace(SOURCE, prefix_group=8))
    t = g.prefetch(100, "a", "turn", 0, 10_000_000)
    assert t.end_us == 1_000_100
    assert g.prefetch(101, "a", "turn", 0, 10_000_000) is t
    assert g.prefetch(102, "a", "next", 1, 20_000).reason == "capacity"
    assert g.prefetch(103, "b", "dup", 0, 20_000).reason == "duplicate"
    g.prefetch(104, "b", "turn", 1, 20_000)
    g.cancel(105, "b", "turn")
    assert set(g.active) == {("a", "turn")}
    assert len(g.warmups(2)) == 1
    g.cancel(5_000, "a", "turn")
    assert not g.active and g.warmups(2)[2].deadline_us == 5_000
    with pytest.raises(ValueError, match="chronological"):
        g.cancel(4_999, "a", "turn")


def test_quotas_and_release_at_deadline():
    g = Gateway(Limits(prefix_tokens=256), (3, 8))
    g.submit(0, SOURCE)
    g.submit(1, replace(SOURCE, prefix_group=8))
    g.prefetch(100, "a", "first", 0, 5_000)
    assert g.prefetch(101, "b", "second", 1, 5_000).reason == "capacity"
    assert g.prefetch(5_100, "b", "third", 1, 5_000).prefix == (8, 256)
    assert set(g.active) == {("b", "third")}


@pytest.mark.parametrize(
    ("changes", "outcome", "jobs"),
    [
        ({"arrival_us": 1}, "unknown_prefix", 0),
        ({"source_id": 20}, "unknown_prefix", 0),
        ({"arrival_us": 500_001}, "late", 0),
        ({"arrival_us": 500_000}, "demand", 0),
        ({"cancel_us": 101_000}, "cancelled", 0),
        ({"cancel_us": 500_000}, "cancelled", 1),
        ({"ttl_us": 400_000}, "expired", 1),
        ({"request_id": None}, "expired", 1),
    ],
)
def test_replay_boundaries_and_client_retries(changes, outcome, jobs):
    h = replace(SIGNAL, **changes)
    g = replay(Trace(42, (SOURCE, FINAL), (h, h), (3,)))
    assert not g.active
    assert len(g.tickets) == 1
    assert g.tickets["reader", "next"].reason == outcome
    assert len(g.warmups(2)) == jobs


def test_foreign_demand_cannot_consume_or_cancel_a_ticket():
    trace = Trace(42, (SOURCE, replace(FINAL, client_id="another")), (SIGNAL,), (3,))
    g = replay(trace)
    assert g.tickets["reader", "next"].demand_id is None
    assert g.warmups(2)[2].deadline_us == 600_000
