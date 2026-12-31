"""An approximate eviction signal from two aggregate vLLM metrics snapshots."""

import asyncio
from dataclasses import dataclass

from .vllm import CacheSample, VLLMBackend


@dataclass(slots=True)
class Baseline:
    """Shared by histories registered before the next worker sample."""

    sample: CacheSample | None = None
    epoch: int = 0


class CachePressure:
    """Batch registrations into one delayed metrics read per worker, without polling."""

    def __init__(self, backend: VLLMBackend, min_age: int):
        self._backend = backend
        self._delay = min(5.0, min_age / 2)
        self._pending: Baseline | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._task: asyncio.Task | None = None
        self._latest: CacheSample | None = None
        self._epoch = 0

    def baseline(self) -> Baseline:
        if self._pending is None:
            self._pending = Baseline()
            if self._task is None:
                self._schedule()
        return self._pending

    def _schedule(self):
        self._timer = asyncio.get_running_loop().call_later(self._delay, self._start)

    def _start(self):
        self._timer = None
        batch, self._pending = self._pending, None
        self._task = asyncio.create_task(self._capture(batch))

    async def _capture(self, batch: Baseline):
        try:
            sample = await self._backend.cache_sample()
            if sample is not None:
                self._observe(sample)
                batch.sample = sample
                batch.epoch = self._epoch
        except Exception:
            # A failed scrape must never establish evidence of eviction.
            pass
        finally:
            self._task = None
            if self._pending is not None:
                self._schedule()

    def observe_load_check(self):
        self._observe(self._backend.last_cache_sample)

    def _observe(self, sample: CacheSample | None):
        if sample is None:
            return
        prev = self._latest
        if prev is not None and (
            prev.engine != sample.engine
            or prev.block_size != sample.block_size
            or prev.capacity != sample.capacity
            or sample.computed < prev.computed
        ):
            # A restart or configuration change invalidates every earlier baseline.
            self._epoch += 1
        self._latest = sample

    def likely_evicted(
        self, baseline: Baseline, *, tokens: int, block_size: int, min_turnovers: float
    ) -> bool | None:
        """None means we need a fresh baseline. False means keep accumulating."""
        first = baseline.sample
        current = self._backend.last_cache_sample
        if (
            first is None
            or current is None
            or baseline.epoch != self._epoch
            or current.block_size != block_size
            or tokens > current.capacity
        ):
            return None
        return current.computed - first.computed >= current.capacity * min_turnovers

    async def aclose(self):
        self._pending = None
        if self._timer is not None:
            self._timer.cancel()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
