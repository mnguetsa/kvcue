"""Pressure estimates require measured worker turnover after registration."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from kvcue import KVCue, Residency, Settings, VLLMBackend
from kvcue.vllm import CacheSample

TOKENS = (17,) * 7680
CAPACITY = 16_384
START = 1_000_000


def sample(computed, *, capacity=CAPACITY, block_size=16, engine="0"):
    return CacheSample(capacity, block_size, computed, engine)


def worker():
    target = Mock(spec=VLLMBackend)
    target.cache_sample.return_value = sample(START)
    target.last_cache_sample = sample(START + CAPACITY)
    target.busy.return_value = False
    return target


def source():
    events = Mock(spec=Residency)
    events.block_size = 16
    events.estimate.return_value = None
    return events


def clock(monkeypatch):
    loop = asyncio.get_running_loop()
    now = 100.0
    monkeypatch.setattr(loop, "time", lambda: now)

    async def advance(seconds):
        nonlocal now
        now += seconds
        for _ in range(4):
            await asyncio.sleep(0)  # Run due timers and the baseline task.

    return advance


@pytest.mark.parametrize(
    ("delta", "min_turnovers", "warm"),
    [
        (0, 1, False),
        (CAPACITY - 1, 1, False),
        (CAPACITY, 1, True),
        (CAPACITY, 2, False),
        (CAPACITY // 2, 0.5, True),
    ],
)
def test_requires_both_age_and_new_prefill_volume(monkeypatch, delta, min_turnovers, warm):
    async def run():
        advance = clock(monkeypatch)
        target = worker()
        target.last_cache_sample = sample(START + delta)
        cfg = Settings(mode="smart", heuristic_min_turnovers=min_turnovers)
        async with KVCue({"solo": target}, settings=cfg) as cue:
            key = cue.register("a", TOKENS)
            target.cache_sample.assert_not_awaited()
            await advance(59)
            assert cue.hint("a", key) == "unknown_residency"
            target.busy.assert_not_awaited()
            await advance(1)
            assert cue.hint("a", key) == "queued"
            await cue.drain()
            metrics = cue.metrics("a")
            assert metrics["heuristic_checks"] == 1
            assert metrics.get("heuristic_unavailable", 0) == 0
            assert metrics.get("heuristic_evictions", 0) == int(warm)
            assert target.warm.await_count == int(warm)
            if warm:
                target.warm.assert_awaited_once_with(TOKENS, cache_salt=cue.cache_salt("a"))
                await advance(16)  # Cooldown elapsed, still too soon after warming.
                assert cue.hint("a", key) == "unknown_residency"
            assert cue.placement("a", key) is None

    asyncio.run(run())


@pytest.mark.parametrize(
    "unexpected",
    [
        None,
        sample(0),
        sample(START + CAPACITY, engine="1"),
        sample(START + CAPACITY, block_size=32),
        sample(START + CAPACITY, capacity=8192),
    ],
)
def test_missing_or_changed_worker_data_restarts_measurement(monkeypatch, unexpected):
    async def run():
        advance = clock(monkeypatch)
        target = worker()
        async with KVCue({"default": target}, settings=Settings(mode="smart")) as cue:
            key = cue.register("a", TOKENS)
            await advance(60)
            target.last_cache_sample = unexpected
            assert cue.hint("a", key) == "queued"
            await cue.drain()
            assert cue.metrics("a")["heuristic_unavailable"] == 1
            target.warm.assert_not_awaited()
            await advance(16)
            assert target.cache_sample.await_count == 2
            target.last_cache_sample = sample(START + CAPACITY)
            assert cue.hint("a", key) == "queued"
            await cue.drain()
            target.warm.assert_awaited_once()

    asyncio.run(run())


def test_pin_and_fresh_events_take_priority_over_aggregate_pressure(monkeypatch):
    async def run():
        advance = clock(monkeypatch)
        a, b = worker(), worker()
        a.model = b.model = "chat"
        ea, eb = source(), source()
        cfg = Settings(mode="smart")
        async with KVCue({"a": a, "b": b}, settings=cfg, residency={"a": ea, "b": eb}) as cue:
            key = cue.register("t", TOKENS, worker="b")
            other = cue.register("t", TOKENS)
            await advance(60)
            a.cache_sample.assert_not_awaited()
            b.cache_sample.assert_awaited_once()
            assert cue.hint("t", other) == "queued"
            await cue.drain()
            assert cue.metrics("t")["unknown_residency"] == 1
            # A previously silent socket recovers during the HTTP load check.
            eb.estimate.side_effect = [None, len(TOKENS)]
            assert cue.hint("t", key) == "queued"
            await cue.drain()
            assert cue.metrics("t")["resident_or_short"] == 1
            assert "heuristic_checks" not in cue.metrics("t")
            eb.estimate.side_effect = None
            await advance(16)
            assert cue.hint("t", key) == "queued"
            await cue.drain()
            b.warm.assert_not_awaited()
            await advance(44)
            assert cue.hint("t", key) == "queued"
            await cue.drain()
            b.warm.assert_awaited_once()
            a.warm.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"mode": "active"}, "unknown_residency"),
        ({"mode": "off"}, "off"),
        ({"mode": "smart", "heuristic_enabled": False}, "unknown_residency"),
        ({"mode": "shadow", "allowed_hints": ()}, "ignored_event"),
        ({"mode": "smart", "assume_evicted_after_seconds": 120}, "unknown_residency"),
        ({"mode": "smart", "min_history_tokens": 8192}, "short_history"),
    ],
)
def test_disabling_estimation_avoids_background_metrics(monkeypatch, settings, expected):
    async def run():
        advance = clock(monkeypatch)
        target = worker()
        async with KVCue({"default": target}, settings=Settings(**settings)) as cue:
            key = cue.register("t", TOKENS)
            await advance(90)
            assert cue.hint("t", key) == expected
            target.cache_sample.assert_not_awaited()
            target.busy.assert_not_awaited()
            target.warm.assert_not_awaited()

    asyncio.run(run())


def test_busy_worker_with_cached_blocks_resets_fallback_window(monkeypatch):
    async def run():
        advance = clock(monkeypatch)
        target, feed = worker(), source()
        target.busy.return_value = True
        feed.estimate.return_value = len(TOKENS)
        async with KVCue(
            {"a": target}, settings=Settings(mode="smart"), residency={"a": feed}
        ) as cue:
            key = cue.register("t", TOKENS)
            await advance(60)
            assert cue.hint("t", key) == "queued"
            await cue.drain()
            assert cue.metrics("t")["busy"] == 1
            feed.estimate.return_value = None
            target.busy.return_value = False
            await advance(16)
            assert cue.hint("t", key) == "queued"
            await cue.drain()
            assert cue.metrics("t")["unknown_residency"] == 1
            target.warm.assert_not_awaited()

    asyncio.run(run())


def test_batching_is_worker_scoped_and_explicit_estimate_wins(monkeypatch):
    async def run():
        advance = clock(monkeypatch)
        a, b = worker(), worker()
        async with KVCue({"default": a, "other": b}, settings=Settings(mode="smart")) as cue:
            one = cue.register("one", TOKENS)
            two = cue.register("two", TOKENS)
            await advance(60)
            a.cache_sample.assert_awaited_once()
            b.cache_sample.assert_not_awaited()
            assert cue.hint("one", one, cached_tokens=len(TOKENS)) == "resident_or_short"
            assert cue.hint("one", one) == "unknown_residency"
            assert cue.hint("two", two) == "queued"
            await cue.drain()
            a.warm.assert_awaited_once_with(TOKENS, cache_salt=cue.cache_salt("two"))

    asyncio.run(run())


@pytest.mark.parametrize(
    ("busy", "lead", "reason"), [(True, 1000, "busy"), (False, 100, "too_late_after_check")]
)
def test_heuristic_obeys_load_and_lead_time(monkeypatch, busy, lead, reason):
    async def run():
        advance = clock(monkeypatch)
        target = worker()
        target.busy.return_value = busy
        async with KVCue({"default": target}, settings=Settings(mode="smart")) as cue:
            key = cue.register("t", TOKENS)
            await advance(60)
            assert cue.hint("t", key, lead_ms=lead) == "queued"
            await cue.drain()
            assert cue.metrics("t")[reason] == 1
            target.warm.assert_not_awaited()

    asyncio.run(run())


def test_failed_baseline_and_shutdown_during_retry(monkeypatch):
    async def run():
        advance = clock(monkeypatch)
        target = worker()
        target.cache_sample.side_effect = RuntimeError("no data")
        stopped = asyncio.Event()

        async def hold():
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async with KVCue({"default": target}, settings=Settings(mode="smart")) as cue:
            key = cue.register("t", TOKENS)
            await advance(60)
            target.cache_sample = AsyncMock(side_effect=hold)
            assert cue.hint("t", key) == "queued"
            await cue.drain()
            assert cue.metrics("t")["unknown_residency"] == 1
            await advance(5)
            cue.register("t", TOKENS)
        assert stopped.is_set()
        await advance(10)
        target.cache_sample.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize(
    "values",
    [
        {"heuristic_enabled": 1},
        {"heuristic_enabled": "false"},
        {"heuristic_min_age_seconds": 0},
        {"heuristic_min_age_seconds": False},
        {"heuristic_min_turnovers": -1},
        {"heuristic_min_turnovers": float("inf")},
        {"heuristic_min_turnovers": float("nan")},
        {"heuristic_min_turnovers": True},
    ],
)
def test_invalid_heuristic_configuration(values):
    with pytest.raises(ValueError):
        Settings(**values)
