"""Exercise the async SDK on one event loop with deterministic local backends."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from kvcue import Backend, KVCue, Settings

TOKENS = (17,) * 4096


def backend():
    worker = AsyncMock(spec=Backend)
    worker.busy.return_value = False
    worker.healthy.return_value = True
    return worker


@pytest.mark.parametrize(
    ("mode", "decision", "result"),
    [("off", "off", "off"), ("shadow", "queued", "would_warm"), ("active", "queued", "completed")],
)
def test_modes_only_active_dispatches_complete_blocks(mode, decision, result):
    async def run():
        worker = backend()
        async with KVCue({"default": worker}, settings=Settings(mode=mode)) as cue:
            tokens = [*TOKENS, 99]
            handle = cue.register("a", tokens)
            tokens[0] = 88
            assert cue.hint("a", handle, cached_tokens=0) == decision
            await cue.drain()
            counts = cue.metrics("a")
            assert counts[result] == 1 and counts["inflight"] == 0
            assert worker.busy.await_count == int(mode != "off")
            if mode == "active":
                worker.warm.assert_awaited_once_with(TOKENS, cache_salt=cue.cache_salt("a"))
                assert counts["prepared_tokens"] == len(TOKENS)
            else:
                worker.warm.assert_not_awaited()
        worker.aclose.assert_awaited_once()

    asyncio.run(run())


def test_cross_tenant_control_is_noop_and_salts_are_private():
    async def run():
        worker = backend()
        async with KVCue({"default": worker}, settings=Settings(mode="active")) as cue:
            a, b = cue.register("a", TOKENS), cue.register("b", TOKENS)
            assert a != b and cue.cache_salt("a") != cue.cache_salt("b")
            assert cue.hint("b", a, cached_tokens=0) == "unknown"
            assert cue.hint("a", a, cached_tokens=0) == "queued"
            cue.cancel("b", a)
            cue.forget("b", a)
            await cue.drain()
            assert cue.metrics("a")["handles"] == 1
            assert cue.metrics("b").get("completed", 0) == 0
            worker.warm.assert_awaited_once_with(TOKENS, cache_salt=cue.cache_salt("a"))

    asyncio.run(run())


def test_admission_checks_missing_tokens_and_estimated_time_before_dispatch():
    async def run():
        cfg = Settings(setup_ms=100, ms_per_token=0.125)
        async with KVCue({"default": backend()}, settings=cfg) as cue:
            key = cue.register("a", TOKENS * 2)
            assert cue.hint("a", key, cached_tokens=None) == "unknown_residency"
            assert cue.hint("a", key, cached_tokens=4112) == "resident_or_short"
            assert cue.hint("a", key, cached_tokens=4096, lead_ms=611) == "too_late"
            assert cue.hint("a", key, cached_tokens=4096, lead_ms=612) == "queued"
            assert cue.hint("a", key, cached_tokens=4096) == "duplicate"
            await cue.drain()
            assert cue.hint("a", key, cached_tokens=4096) == "duplicate"

    asyncio.run(run())


@pytest.mark.parametrize(
    "limit", [{"max_handles": 1}, {"handles_per_tenant": 1}, {"max_stored_tokens": 4096}]
)
def test_forget_releases_bounded_history_storage(limit):
    async def run():
        cfg = Settings(max_prefix_tokens=4096, **limit)
        async with KVCue({"default": backend()}, settings=cfg) as cue:
            key = cue.register("a", TOKENS)
            with pytest.raises(OverflowError):
                cue.register("a", TOKENS)
            cue.forget("a", key)
            assert cue.hint("a", key, cached_tokens=0) == "unknown"
            assert cue.register("a", TOKENS) != key
            assert cue.metrics("a")["registration_limit"] == 1

    asyncio.run(run())


def test_expiry_and_rate_window_use_monotonic_time(monkeypatch):
    async def run():
        cfg = Settings(max_tenants=1, ttl_seconds=90, per_tenant_per_minute=1)
        loop = asyncio.get_running_loop()
        # A fractional origin exposes rounding when subtracting the rate window.
        now = 68.003
        with monkeypatch.context() as clock:
            clock.setattr(loop, "time", lambda: now)
            async with KVCue({"default": backend()}, settings=cfg) as cue:
                cue.cache_salt("a")
                with pytest.raises(OverflowError):
                    cue.cache_salt("b")
                first, second = cue.register("a", TOKENS), cue.register("a", TOKENS)
                assert cue.hint("a", first, cached_tokens=0) == "queued"
                await cue.drain()
                assert cue.hint("a", second, cached_tokens=0) == "rate_limited"
                now += 60
                assert cue.hint("a", second, cached_tokens=0) == "queued"
                await cue.drain()
                now += 30
                assert cue.hint("a", first, cached_tokens=0) == "unknown"
                # The first expires on access. Let the timer remove the untouched one.
                checkpoint = asyncio.Event()
                loop.call_at(now, checkpoint.set)
                await checkpoint.wait()
                assert cue.metrics("a")["handles"] == 0

    asyncio.run(run())


def test_worker_tenant_and_global_limits_release_after_early_cancellation():
    async def run():
        workers = {key: backend() for key in ("x", "y", "z")}
        records = []
        async with KVCue(
            workers, settings=Settings(max_inflight=2), on_decision=records.append
        ) as cue:
            a = cue.register("a", TOKENS, "x")
            b = cue.register("b", TOKENS, "y")
            c = cue.register("c", TOKENS, "z")
            assert cue.hint("a", a, cached_tokens=0) == "queued"
            assert cue.hint("b", cue.register("b", TOKENS, "x"), cached_tokens=0) == "capacity"
            assert cue.hint("a", cue.register("a", TOKENS, "y"), cached_tokens=0) == "capacity"
            assert cue.hint("b", b, cached_tokens=0) == "queued"
            assert cue.hint("c", c, cached_tokens=0) == "capacity"
            cue.cancel("a", a)
            await cue.drain()
            workers["x"].busy.assert_not_awaited()
            assert cue.metrics("a")["cancelled"] == 1
            assert sorted(r["decision"] for r in records) == [
                "cancelled",
                "capacity",
                "capacity",
                "capacity",
                "would_warm",
            ]
            assert cue.hint("c", c, cached_tokens=0) == "queued"
            await cue.drain()

    asyncio.run(run())


def test_close_cancels_running_preparation_before_closing_backend():
    async def run():
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def hold(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        worker = backend()
        worker.warm.side_effect = hold
        cue = KVCue({"default": worker}, settings=Settings(mode="active"))
        key = cue.register("a", TOKENS)
        assert cue.hint("a", key, cached_tokens=0) == "queued"
        await asyncio.wait_for(started.wait(), 1)
        await cue.aclose()
        assert stopped.is_set() and not await cue.healthy()
        await cue.aclose()
        worker.aclose.assert_awaited_once()
        with pytest.raises(RuntimeError):
            cue.hint("a", key, cached_tokens=0)

    asyncio.run(run())


def test_cancelled_close_waiter_preserves_shutdown_for_other_callers():
    async def run():
        started = asyncio.Event()
        proceed = asyncio.Event()
        finished = asyncio.Event()

        async def shutdown():
            started.set()
            await proceed.wait()
            finished.set()

        worker = backend()
        worker.aclose.side_effect = shutdown
        cue = KVCue({"default": worker})
        first = asyncio.create_task(cue.aclose())
        await asyncio.wait_for(started.wait(), 1)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        retry = asyncio.create_task(cue.aclose())
        await asyncio.sleep(0)
        assert not retry.done()
        proceed.set()
        await asyncio.wait_for(retry, 1)
        assert finished.is_set()
        worker.aclose.assert_awaited_once()

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["busy", "backend_error", "timeout"])
def test_backend_failures_release_capacity_and_hide_errors(reason):
    async def run():
        worker = backend()
        if reason == "busy":
            worker.busy.return_value = True
        elif reason == "backend_error":
            worker.warm.side_effect = RuntimeError("sensitive upstream message")
        else:
            worker.busy.side_effect = asyncio.Event().wait
        cfg = Settings(mode="active", timeout_seconds=0.05, setup_ms=1, ms_per_token=0.001)
        records = []
        async with KVCue({"default": worker}, settings=cfg, on_decision=records.append) as cue:
            handle = cue.register("a", TOKENS)
            assert cue.hint("a", handle, cached_tokens=0) == "queued"
            await asyncio.wait_for(cue.drain(), 1)
            counts = cue.metrics("a")
            assert counts[reason] == 1 and counts["inflight"] == 0
            assert "sensitive" not in repr(counts)
            assert records == [dict(mode="active", event="typing", tokens=4096, decision=reason)]
            assert worker.warm.await_count == int(reason == "backend_error")

    asyncio.run(run())


def test_observer_failure_does_not_change_admission():
    def broken(record):
        raise OSError("private")

    async def run():
        async with KVCue({"default": backend()}, on_decision=broken) as cue:
            handle = cue.register("a", TOKENS)
            assert cue.hint("a", handle, cached_tokens=0) == "queued"
            await cue.drain()
            assert cue.hint("a", handle, cached_tokens=0) == "duplicate"
            counts = cue.metrics("a")
            assert counts["would_warm"] == counts["duplicate"] == 1
            assert counts["log_errors"] == counts["hints"] == 2

    asyncio.run(run())
