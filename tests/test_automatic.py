"""Automatic cache admission and worker affinity, independent of the wire format."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from kvcue import Backend, KVCue, Residency, Settings

HISTORY = (42,) * 7680


def pool(*counts, mode="smart"):
    workers, sources = {}, {}
    for number, count in enumerate(counts):
        name = f"w{number}"
        worker = workers[name] = AsyncMock(spec=Backend)
        worker.busy.return_value = False
        source = sources[name] = AsyncMock(spec=Residency)
        source.block_size = 16
        source.estimate.return_value = count
    cue = KVCue(workers, settings=Settings(mode=mode), residency=sources)
    return cue, list(workers.values()), list(sources.values())


@pytest.mark.parametrize(
    ("cached", "mode", "reason"),
    [
        (7680, "smart", "resident_or_short"),
        (4096, "smart", "resident_or_short"),
        (3584, "smart", "completed"),
        (0, "shadow", "would_warm"),
        (0, "active", "completed"),
    ],
)
def test_selected_worker_and_follow_up_observations(cached, mode, reason):
    async def run():
        cue, (a, b), (first, second) = pool(None, cached, mode=mode)
        async with cue:
            handle = cue.register("app", HISTORY)
            assert cue.hint("app", handle, event="typing") == "queued"
            assert cue.placement("app", handle) is None
            await cue.drain()
            counts = cue.metrics("app")
            assert counts["residency_estimates"] == counts[reason] == 1
            a.busy.assert_not_awaited()
            b.busy.assert_awaited_once()
            assert cue.placement("app", handle) == {"worker": "w1", "cached_tokens": cached}
            assert cue.placement("other", handle) is None
            for source in first, second:
                source.estimate.assert_called_with(HISTORY, cache_salt=cue.cache_salt("app"))
            if reason == "completed":
                b.warm.assert_awaited_once_with(HISTORY, cache_salt=cue.cache_salt("app"))
            else:
                b.warm.assert_not_awaited()
            second.estimate.return_value = 7680
            assert cue.placement("app", handle)["cached_tokens"] == 7680
            second.estimate.return_value = None
            assert cue.placement("app", handle) is None
            cue.forget("app", handle)
            assert cue.placement("app", handle) is None
        for source in first, second:
            source.start.assert_awaited_once()
            source.aclose.assert_awaited_once()

    asyncio.run(run())


def test_busy_worker_fallback_and_explicit_pin():
    async def run():
        cue, (a, b), _ = pool(2048, 7680)
        b.busy.return_value = True
        async with cue:
            auto = cue.register("app", HISTORY)
            with pytest.raises(ValueError, match="pinned"):
                cue.hint("app", auto, cached_tokens=0)
            assert "hints" not in cue.metrics("app")
            assert cue.hint("app", auto) == "queued"
            await cue.drain()
            assert cue.placement("app", auto) == {"worker": "w0", "cached_tokens": 2048}
            pinned = cue.register("app", HISTORY, worker="w1")
            assert cue.hint("app", pinned) == "queued"
            await cue.drain()
            assert cue.placement("app", pinned) is None
            assert cue.metrics("app")["busy"] == 1
            assert b.busy.await_count == 2
            a.warm.assert_awaited_once()
            b.warm.assert_not_awaited()
            b.busy.return_value = False
            manual = cue.register("app", HISTORY, worker="w1")
            assert cue.hint("app", manual, cached_tokens=0) == "queued"
            await cue.drain()
            b.warm.assert_awaited_once()
            assert cue.placement("app", manual) is None

    asyncio.run(run())


def test_stale_malformed_or_failing_sources_never_count_as_cold():
    async def run():
        cue, workers, sources = pool(None, -16, 1, 7696, False, 0)
        sources[-1].estimate.side_effect = RuntimeError
        async with cue:
            handle = cue.register("app", HISTORY)
            assert cue.hint("app", handle) == "queued"
            await cue.drain()
            assert cue.metrics("app")["unknown_residency"] == 1
            assert cue.placement("app", handle) is None
            for worker in workers:
                worker.busy.assert_not_awaited()
                worker.warm.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("second", "reason"),
    [(None, "unknown_residency"), (7680, "resident_or_short"), (0, "too_late_after_check")],
)
def test_recheck_residency_and_time_after_load_probe(second, reason):
    async def run():
        cue, (worker,), (source,) = pool(0)
        source.estimate.side_effect = [0, second]
        async with cue:
            key = cue.register("app", HISTORY)
            assert cue.hint("app", key, lead_ms=100) == "queued"
            await cue.drain()
            assert cue.metrics("app")[reason] == 1
            worker.warm.assert_not_awaited()

    asyncio.run(run())


def test_concurrent_hints_do_not_share_a_worker_reservation():
    async def run():
        cue, (a, b), _ = pool(1024, 0)
        started = asyncio.Event()

        async def hold(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        a.warm.side_effect = hold
        async with cue:
            one = cue.register("one", HISTORY)
            assert cue.hint("one", one) == "queued"
            await asyncio.wait_for(started.wait(), 1)
            assert cue.hint("one", one) == "duplicate"
            assert cue.hint("one", cue.register("one", HISTORY)) == "capacity"
            assert cue.hint("two", cue.register("two", HISTORY, "w0")) == "capacity"
            two = cue.register("two", HISTORY)
            assert cue.hint("two", two) == "queued"
            await asyncio.sleep(0)
            cue.cancel("one", one)
            await cue.drain()
            assert cue.placement("one", one) is None
            assert cue.placement("two", two)["worker"] == "w1"
            assert cue.aggregate_metrics()["inflight"] == 0
            assert cue.metrics("one")["cancelled"] == 1
            a.warm.assert_awaited_once()
            b.warm.assert_awaited_once()

    asyncio.run(run())


def test_off_mode_never_subscribes_and_start_failure_cleans_up():
    async def run():
        cue, _, (source,) = pool(0, mode="off")
        async with cue:
            assert cue.hint("app", cue.register("app", HISTORY)) == "off"
        source.start.assert_not_awaited()
        source.estimate.assert_not_called()

        cue, workers, sources = pool(0, 0)
        sources[1].start.side_effect = RuntimeError("unavailable")
        with pytest.raises(RuntimeError, match="unavailable"):
            async with cue:
                pytest.fail("unavailable source")
        for resource in workers + sources:
            resource.aclose.assert_awaited_once()

    asyncio.run(run())
