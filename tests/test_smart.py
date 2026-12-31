"""Smart admission, disabled inputs and per-tenant, per-worker timing adaptation."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from kvcue import Backend, KVCue, Settings


def test_smart_thresholds_and_event_filter():
    async def run():
        worker = AsyncMock(spec=Backend)
        worker.busy.return_value = False
        cfg = Settings(mode="smart", allowed_hints=("resume",), min_history_tokens=6000)
        async with KVCue({"default": worker}, settings=cfg) as cue:
            short = cue.register("a", [1] * 4096)
            key = cue.register("a", [2] * 12288)
            assert cue.hint("a", short, cached_tokens=0) == "ignored_event"
            assert cue.hint("a", short, event="resume", cached_tokens=0) == "short_history"
            assert cue.hint("a", key, event="resume", cached_tokens=8000) == "resident_or_short"
            assert cue.hint("a", key, event="resume", lead_ms=100, cached_tokens=0) == "too_late"
            assert cue.hint("a", key, event="resume") == "unknown_residency"
            assert cue.hint("a", key, event="resume", cached_tokens=6144) == "queued"
            await cue.drain()
            worker.warm.assert_awaited_once()
        async with KVCue({"default": worker}, settings=Settings(allowed_hints=())) as cue:
            assert cue.hint("a", "any", event="resume") == "ignored_event"

    asyncio.run(run())


def test_opt_in_age_estimate_and_tenant_budget(monkeypatch):
    async def run():
        clock = asyncio.get_running_loop()
        # Reconstructing registration time from expiry loses precision here.
        now = 68.003
        monkeypatch.setattr(clock, "time", lambda: now)
        cfg = Settings(
            mode="smart",
            assume_evicted_after_seconds=90,
            max_prefix_tokens=4096,
            tokens_per_tenant=4096,
        )
        worker = AsyncMock(spec=Backend)
        worker.busy.return_value = False
        ids = [10] * 4096
        async with KVCue({"default": worker}, settings=cfg) as cue:
            key = cue.register("a", ids)
            with pytest.raises(OverflowError):
                cue.register("a", ids)
            cue.register("b", ids)
            assert cue.hint("a", key) == "unknown_residency"
            now += 90
            assert cue.hint("a", key, cached_tokens=4096) == "resident_or_short"
            assert cue.hint("a", key) == "queued"
            await cue.drain()
            assert cue.metrics("a")["estimated_eviction"] == 1
            cue.forget("a", key)
            cue.register("a", ids)

    asyncio.run(run())


def test_slow_preparation_changes_only_that_tenant_and_worker(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        now = loop.time()
        monkeypatch.setattr(loop, "time", lambda: now)
        worker = AsyncMock(spec=Backend)
        worker.busy.return_value = False

        async def slow(*args, **kwargs):
            nonlocal now
            now += 0.55

        worker.warm.side_effect = slow
        cfg = Settings(mode="smart", timing_weight=1)
        async with KVCue({"default": worker, "peer": AsyncMock(spec=Backend)}, settings=cfg) as cue:
            ids = [1] * 4096
            assert cue.hint("a", cue.register("a", ids), cached_tokens=0) == "queued"
            await cue.drain()
            opts = {"cached_tokens": 0, "lead_ms": 300}
            assert cue.hint("a", cue.register("a", ids), **opts) == "too_late"
            assert cue.hint("a", cue.register("a", ids, "peer"), **opts) == "queued"
            assert cue.hint("b", cue.register("b", ids), **opts) == "queued"

    asyncio.run(run())


@pytest.mark.parametrize(
    "bad",
    [
        {"allowed_hints": "typing"},
        {"allowed_hints": ["a b"]},
        {"min_missing_fraction": 2},
        {"timing_weight": float("nan")},
        {"setup_ms": False},
        {"mode": "force"},
        {"assume_evicted_after_seconds": 900},
        {"timeout_seconds": 90},
    ],
)
def test_config_errors(bad):
    with pytest.raises(ValueError):
        Settings(**bad)
