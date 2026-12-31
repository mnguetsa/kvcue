"""Small synthetic histories for the private-cache event replay."""

import pytest
from trace_replay import PrefixCache, run
from trace_workload import Options, Signal, Turn


def root(i, at):
    return Turn(at, -1, i, 4096, 1, ((i, 4096),))


def test_lru_retains_prefix_blocks_and_republishes_without_double_counting():
    cache = PrefixCache(64)
    history = ((0, 32), (1, 32))
    cache.publish(history)
    cache.publish(((2, 16),))
    assert cache.lookup(history) == 48
    cache.publish(history)
    assert cache.lookup(history) == cache.used == 64
    assert cache.lookup(((2, 16),)) == 0
    cache.publish(((3, 48),))
    assert cache.lookup(history) == 16
    assert cache.used == 64


def test_paired_warming_helps_evicted_history_and_skips_resident_history():
    turns = [root(0, 0), root(1, 200), Turn(1000, 0, 0, 4112, 1, ((0, 4096), (2, 16)))]
    hint = Signal(500, 0, 2, "correct")
    cold = Options(workers=1, capacity=4096)
    off = run(turns, cold, [hint], "off")
    warm = run(turns, cold, [hint], "selective")
    assert off.hits == [0, 0, 0]
    assert warm.hits == [0, 0, 4096]
    assert hint.at < warm.ready[2] < turns[2].at
    assert warm.ttft[2] < off.ttft[2]
    assert warm.costs["warm_prefill"] == 4097
    assert warm.costs["demand_prefill"] == off.costs["demand_prefill"] - 4096

    resident = Options(workers=1, capacity=8192)
    hit = run(turns, resident, [hint], "selective")
    assert hit.ttft == run(turns, resident, [], "off").ttft
    assert hit.signals["short_or_cached"] == 1
    assert hit.costs["warm_prefill"] == 0


@pytest.mark.parametrize("policy", ["always", "selective"])
def test_wrong_and_abandoned_work_is_charged_and_reservations_release(policy):
    turns = [
        root(0, 0),
        root(1, 200),
        root(2, 400),
        Turn(1000, 2, 2, 4112, 1, ((2, 4096), (3, 16))),
    ]
    opt = Options(workers=1, clients=1, capacity=4096)
    hints = [Signal(600, 0, 3, "wrong"), Signal(800, 1, None, "abandoned")]
    off = run(turns, opt, hints, "off")
    assert off.ttft == run(turns, opt, [], "off").ttft
    assert off.signals["received"] == 2
    assert off.signals["sent"] == off.costs["warm_prefill"] == 0
    result = run(turns, opt, hints, policy)
    assert result.costs["wrong_prefill"] == result.costs["abandoned_prefill"] == 4097
    assert result.costs["warm_prefill"] == 8194
    assert result.hits[-1] == 0 and off.hits[-1] == 4096
    assert result.costs["slot_ms"] - off.costs["slot_ms"] == pytest.approx(
        result.costs["warm_slot_ms"] + 4096 * opt.ms_per_prompt
    )
    assert result.ready == {}


def test_unfinished_and_superseded_histories_cannot_be_prepared():
    turns = [root(0, 0), Turn(500, 0, 0, 4112, 1, ((0, 4096), (1, 16)))]
    hints = [Signal(1, 0, 1, "correct"), Signal(500, 0, None, "abandoned")]
    result = run(turns, Options(workers=1), hints, "always")
    assert result.signals["unavailable"] == 2
    assert result.costs["warm_prefill"] == 0
    assert result.ready == {}


def test_simultaneous_demand_gets_priority_and_last_slot_is_reserved():
    turns = [root(0, 0), root(1, 200), root(2, 400)]
    opt = Options(workers=1, capacity=4096, slots=2)
    hints = [Signal(400, 0, None, "abandoned")]
    selective = run(turns, opt, hints, "selective")
    assert selective.signals["busy"] == 1
    assert selective.signals["sent"] == 0
    assert run(turns, opt, hints, "always").signals["sent"] == 1


def test_late_warmup_does_not_publish_before_completion():
    turns = [root(0, 0), root(1, 200), Turn(550, 0, 0, 4112, 1, ((0, 4096), (2, 16)))]
    hints = [Signal(500, 0, 2, "correct"), Signal(510, 0, None, "abandoned")]
    result = run(turns, Options(workers=1, capacity=4096), hints, "selective")
    assert result.signals["busy"] == 1
    assert result.ready[2] > turns[2].at
    assert result.hits[2] == 0
    assert result.costs["warm_prefill"] == 4097
