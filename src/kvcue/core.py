"""Bounded speculation for a trusted application on one asyncio event loop."""

import asyncio
import math
import re
import secrets
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .heuristic import Baseline, CachePressure
from .vllm import VLLMBackend


class Backend(Protocol):
    """One direct destination. Return busy if load information is unavailable."""

    async def busy(self) -> bool: ...

    async def warm(self, token_ids: tuple[int, ...], *, cache_salt: str) -> None: ...

    async def healthy(self) -> bool: ...

    async def aclose(self) -> None: ...


class Residency(Protocol):
    """Local, tenant-scoped observations for one direct worker."""

    block_size: int

    async def start(self) -> None: ...

    def estimate(self, token_ids: tuple[int, ...], *, cache_salt: str) -> int | None: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Settings:
    """Conservative defaults for a pilot. Tune service estimates per model."""

    mode: str = "shadow"
    allowed_hints: tuple[str, ...] = ("typing",)
    block_size: int = 16
    min_history_tokens: int = 4096
    min_missing_tokens: int = 4096
    min_missing_fraction: float = 0.5
    assume_evicted_after_seconds: int | None = None
    timing_weight: float = 0.25
    max_prefix_tokens: int = 32768
    max_stored_tokens: int = 1_048_576
    tokens_per_tenant: int = 262_144
    max_handles: int = 1024
    handles_per_tenant: int = 128
    max_tenants: int = 128
    ttl_seconds: int = 900
    cooldown_seconds: int = 15
    max_inflight: int = 4
    per_tenant_per_minute: int = 30
    timeout_seconds: float = 3.0
    setup_ms: float = 100
    ms_per_token: float = 0.015
    heuristic_enabled: bool = True
    heuristic_min_age_seconds: int = 60
    heuristic_min_turnovers: float = 1.0

    def __post_init__(self):
        if self.mode not in ("off", "shadow", "smart", "active"):
            raise ValueError("mode must be off, shadow, smart or active")
        if not isinstance(self.allowed_hints, (tuple, list)):
            raise ValueError("allowed_hints must be a list of event names")
        for event in self.allowed_hints:
            _name(event)
        object.__setattr__(self, "allowed_hints", tuple(dict.fromkeys(self.allowed_hints)))
        for key in self.__slots__:
            if key in ("mode", "allowed_hints"):
                continue
            value = getattr(self, key)
            if key == "assume_evicted_after_seconds" and value is None:
                continue
            if key == "heuristic_enabled":
                if type(value) is not bool:
                    raise ValueError("heuristic_enabled must be a boolean")
                continue
            if key in ("min_missing_fraction", "timing_weight"):
                if type(value) not in (int, float) or not 0 <= value <= 1:
                    raise ValueError(f"{key} must be in [0, 1]")
                continue
            if key in ("timeout_seconds", "setup_ms", "ms_per_token", "heuristic_min_turnovers"):
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{key} must be finite and positive")
            elif type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not self.block_size <= self.min_missing_tokens <= self.max_prefix_tokens:
            raise ValueError("check block size, minimum missing tokens and prefix limit")
        if min(self.max_stored_tokens, self.tokens_per_tenant) < self.max_prefix_tokens:
            raise ValueError("storage must accommodate at least one maximum-length prefix")
        if self.mode in ("smart", "shadow") and self.min_history_tokens > self.max_prefix_tokens:
            raise ValueError("history threshold exceeds prefix limit")
        if (
            self.assume_evicted_after_seconds
            and self.assume_evicted_after_seconds >= self.ttl_seconds
        ):
            raise ValueError("the eviction estimate must precede expiry")
        if self.timeout_seconds > 60:
            raise ValueError("timeout_seconds cannot exceed 60")


@dataclass(slots=True)
class _Tenant:
    salt: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    counts: Counter = field(default_factory=Counter)
    recent: deque = field(default_factory=deque)
    handles: int = 0
    stored: int = 0
    slowdown: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True, repr=False)
class _Prefix:
    tenant: str
    worker: str | None
    tokens: tuple[int, ...]
    registered_at: float
    expires: float
    timer: asyncio.TimerHandle
    retry_at: float = 0
    selected: str | None = None
    observed_at: float = 0
    baseline: Baseline | None = None


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        raise ValueError("expected a short tenant or worker name")


class KVCue:
    """An optional side channel. Normal submissions never wait on this object."""

    def __init__(
        self,
        backends: Mapping[str, Backend],
        *,
        settings: Settings | None = None,
        residency: Mapping[str, Residency] | None = None,
        on_decision: Callable[[dict[str, str | int | None]], None] | None = None,
    ) -> None:
        if not backends:
            raise ValueError("configure at least one backend")
        for worker in backends:
            _name(worker)
        self.settings = settings or Settings()
        self._on_decision = on_decision
        self._backends = dict(backends)
        self._residency = dict(residency or {})
        if residency is not None:
            if self._residency.keys() != self._backends.keys() or any(
                source.block_size != self.settings.block_size for source in residency.values()
            ):
                raise ValueError("configure a matching residency source for each worker")
            endpoints = {getattr(source, "endpoint", id(source)) for source in residency.values()}
            if len(endpoints) != len(residency):
                raise ValueError("use a distinct event source per worker")
            origins = {getattr(b, "origin", id(b)) for b in self._backends.values()}
            if len(origins) != len(self._backends):
                raise ValueError("use a distinct inference origin per worker")
            models = {getattr(backend, "model", None) for backend in self._backends.values()}
            if len(models) != 1:
                raise ValueError("automatic worker selection requires one model")
            if self.settings.assume_evicted_after_seconds is not None:
                raise ValueError("cannot combine residency sources and age-based eviction")
        cfg = self.settings
        self._pressure: dict[str, CachePressure] = {}
        if (
            cfg.mode in ("smart", "shadow")
            and cfg.heuristic_enabled
            and cfg.allowed_hints
            and cfg.assume_evicted_after_seconds is None
            and cfg.heuristic_min_age_seconds < cfg.ttl_seconds
        ):
            self._pressure = {
                name: CachePressure(backend, cfg.heuristic_min_age_seconds)
                for name, backend in self._backends.items()
                if isinstance(backend, VLLMBackend)
            }
        self._tenants: dict[str, _Tenant] = {}
        self._entries: dict[str, _Prefix] = {}
        self._jobs: dict[str, asyncio.Task] = {}
        # A tenant owns at most one attempt. Selection can move its reservation
        # between workers, but never hold more than one worker at a time.
        self._reserved: dict[str, str | None] = {}
        self._stored = 0
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    def _tenant(self, name: str) -> _Tenant:
        _name(name)
        if self._closed:
            raise RuntimeError("controller closed")
        if name not in self._tenants:
            if len(self._tenants) >= self.settings.max_tenants:
                raise OverflowError("tenant limit")
            self._tenants[name] = _Tenant()
        return self._tenants[name]

    def cache_salt(self, tenant: str) -> str:
        """Use this same private value on ordinary inference for this tenant."""
        return self._tenant(tenant).salt

    def register(self, tenant: str, token_ids: Sequence[int], worker: str | None = None) -> str:
        """Register a completed prompt, dropping any trailing incomplete block."""
        if worker is None:
            if len(self._backends) == 1:
                worker = next(iter(self._backends))
            elif not self._residency:
                worker = "default"
        if worker is not None:
            _name(worker)
            if worker not in self._backends:
                raise ValueError("unknown worker")
        cfg = self.settings
        if not isinstance(token_ids, (list, tuple)) or not (
            cfg.block_size <= len(token_ids) <= cfg.max_prefix_tokens
        ):
            raise ValueError("history length is outside configured bounds")
        if any(type(t) is not int or not 0 <= t < 2**31 for t in token_ids):
            raise ValueError("invalid token IDs")
        loop = asyncio.get_running_loop()
        state = self._tenant(tenant)
        size = len(token_ids) // cfg.block_size * cfg.block_size
        if (
            self._stored + size > cfg.max_stored_tokens
            or state.stored + size > cfg.tokens_per_tenant
            or len(self._entries) >= cfg.max_handles
            or state.handles >= cfg.handles_per_tenant
        ):
            state.counts["registration_limit"] += 1
            raise OverflowError("history capacity reached")
        key = secrets.token_urlsafe(24)
        registered_at = loop.time()
        expires = registered_at + cfg.ttl_seconds
        timer = loop.call_at(expires, self._remove, key)
        entry = _Prefix(tenant, worker, tuple(token_ids[:size]), registered_at, expires, timer)
        self._entries[key] = entry
        self._observe_prefix(entry)
        self._stored += size
        state.stored += size
        state.handles += 1
        state.counts["registered"] += 1
        return key

    def _observe_prefix(self, entry: _Prefix) -> None:
        """Only track pressure for a known destination, never guess a route."""
        pressure = self._pressure.get(entry.worker)
        if pressure is not None and len(entry.tokens) >= max(
            self.settings.min_history_tokens, self.settings.min_missing_tokens
        ):
            entry.observed_at = asyncio.get_running_loop().time()
            entry.baseline = pressure.baseline()

    def _can_estimate(self, entry: _Prefix) -> bool:
        return (
            entry.baseline is not None
            and asyncio.get_running_loop().time()
            >= entry.observed_at + self.settings.heuristic_min_age_seconds
        )

    def _remove(self, key):
        entry = self._entries.pop(key, None)
        if entry is not None:
            entry.timer.cancel()
            self._stored -= len(entry.tokens)
            self._tenants[entry.tenant].stored -= len(entry.tokens)
            self._tenants[entry.tenant].handles -= 1
            if key in self._jobs:
                self._jobs[key].cancel()

    def _lookup(self, tenant, key):
        if not isinstance(key, str) or len(key) > 128:
            return None
        entry = self._entries.get(key)
        if entry is None or entry.tenant != tenant:
            return None
        if entry.expires <= asyncio.get_running_loop().time():
            self._remove(key)
            return None
        return entry

    def hint(
        self,
        tenant: str,
        handle: str,
        *,
        event: str = "typing",
        cached_tokens: int | None = None,
        lead_ms: int = 1000,
    ) -> str:
        """Schedule a load check. A queued decision is not evidence of a cache hit."""
        state = self._tenant(tenant)
        cfg = self.settings
        _name(event)
        if type(lead_ms) is not int or not 1 <= lead_ms <= 60000:
            raise ValueError("lead_ms must be in [1, 60000]")
        if cached_tokens is not None and (type(cached_tokens) is not int or cached_tokens < 0):
            raise ValueError("cached_tokens must be a nonnegative estimate or None")

        allowed = event in cfg.allowed_hints
        entry = self._lookup(tenant, handle) if cfg.mode != "off" and allowed else None
        if cached_tokens is not None and entry is not None and entry.worker is None:
            raise ValueError("an explicit cache estimate requires a pinned worker")

        state.counts["hints"] += 1
        tokens = None

        def decide(reason: str) -> str:
            state.counts[reason] += 1
            if self._on_decision is not None:
                # Only operator-configured event names may leave the controller.
                record = {
                    "mode": cfg.mode,
                    "event": event if allowed else "other",
                    "tokens": tokens,
                    "decision": reason,
                }
                try:
                    self._on_decision(record)
                except Exception:
                    state.counts["log_errors"] += 1
            return reason

        if cfg.mode == "off":
            return decide("off")
        if not allowed:
            return decide("ignored_event")
        if entry is None:
            return decide("unknown")
        tokens = len(entry.tokens)
        loop = asyncio.get_running_loop()
        now = loop.time()
        smart = cfg.mode in ("shadow", "smart")
        if smart and tokens < cfg.min_history_tokens:
            return decide("short_history")
        budget = min(lead_ms / 1000, entry.expires - now, cfg.timeout_seconds)
        if cached_tokens is None and not self._residency:
            threshold = cfg.assume_evicted_after_seconds
            if smart and threshold is not None and now >= entry.registered_at + threshold:
                state.counts["estimated_eviction"] += 1
                cached_tokens = 0
            elif not self._can_estimate(entry):
                return decide("unknown_residency")
        if cached_tokens is not None:
            if cached_tokens > 0:
                self._observe_prefix(entry)
            estimate = self._cost(tokens, cached_tokens)
            if estimate is None:
                return decide("resident_or_short")
            if budget < estimate * state.slowdown.get(entry.worker, 1.0):
                return decide("too_late")
        if handle in self._jobs or entry.retry_at > now:
            return decide("duplicate")
        if (
            len(self._jobs) >= cfg.max_inflight
            or tenant in self._reserved
            or (entry.worker is not None and entry.worker in self._reserved.values())
        ):
            return decide("capacity")
        while state.recent and state.recent[0] + 60 <= now:
            state.recent.popleft()
        if len(state.recent) >= cfg.per_tenant_per_minute:
            return decide("rate_limited")
        state.recent.append(now)
        entry.retry_at = now + cfg.cooldown_seconds
        entry.selected = None
        self._reserved[tenant] = entry.worker
        task = loop.create_task(self._prepare(entry, state, now + budget, cached_tokens))
        self._jobs[handle] = task

        def release(done):
            self._jobs.pop(handle, None)
            del self._reserved[tenant]
            reason = "cancelled" if done.cancelled() else done.result()
            if reason not in ("completed", "would_warm", "resident_or_short"):
                entry.selected = None
            decide(reason)

        # A task cancelled before first execution never reaches a finally block.
        task.add_done_callback(release)
        state.counts["queued"] += 1
        return "queued"

    def _cost(self, tokens: int, cached: int) -> float | None:
        cfg = self.settings
        missing = tokens - cached
        if missing < cfg.min_missing_tokens or (
            cfg.mode in ("smart", "shadow") and missing < cfg.min_missing_fraction * tokens
        ):
            return None
        return (cfg.setup_ms + cfg.ms_per_token * missing) / 1000

    def _cached(self, entry: _Prefix, worker: str) -> int | None:
        if worker not in self._residency:
            return None
        try:
            count = self._residency[worker].estimate(
                entry.tokens, cache_salt=self._tenants[entry.tenant].salt
            )
        except Exception:
            return None
        if (
            type(count) is int
            and 0 <= count <= len(entry.tokens)
            and not count % self.settings.block_size
        ):
            return count
        return None

    def placement(self, tenant: str, handle: str) -> dict[str, str | int] | None:
        """Latest automatically selected worker and current estimate, without waiting."""
        entry = self._lookup(tenant, handle)
        if entry is None or entry.selected is None:
            return None
        cached = self._cached(entry, entry.selected)
        if cached is None:
            return None
        return {"worker": entry.selected, "cached_tokens": cached}

    async def _busy(self, worker: str) -> bool:
        busy = await self._backends[worker].busy()
        if worker in self._pressure:
            self._pressure[worker].observe_load_check()
        return busy is not False

    async def _fallback(self, entry: _Prefix, state: _Tenant) -> int | str:
        """Budget for a full prefill only when age and measured turnover agree."""
        worker = entry.worker
        if worker is None or entry.baseline is None or not self._can_estimate(entry):
            return "unknown_residency"
        if await self._busy(worker):
            return "busy"
        # A previously silent stream can recover while /metrics is in flight.
        cached = self._cached(entry, worker)
        if cached is not None:
            state.counts["residency_estimates"] += 1
            entry.selected = worker
            if cached > 0:
                self._observe_prefix(entry)
            return cached
        pressure = self._pressure[worker]
        state.counts["heuristic_checks"] += 1
        likely = pressure.likely_evicted(
            entry.baseline,
            tokens=len(entry.tokens),
            block_size=self.settings.block_size,
            min_turnovers=self.settings.heuristic_min_turnovers,
        )
        if likely is None:
            # Re-establish evidence after a missing sample or a worker restart.
            state.counts["heuristic_unavailable"] += 1
            entry.baseline = pressure.baseline()
        if not likely:
            return "unknown_residency"
        state.counts["heuristic_evictions"] += 1
        return 0

    async def _select(self, entry: _Prefix, state: _Tenant) -> int | str:
        """Check candidates in descending prefix order, reserving one at a time."""
        pool = (entry.worker,) if entry.worker is not None else self._backends
        candidates = []
        for worker in pool:
            cached = self._cached(entry, worker)
            if cached is not None:
                candidates.append((worker, cached))
        if not candidates:
            return await self._fallback(entry, state)
        state.counts["residency_estimates"] += 1
        reason = "capacity"
        for worker, observed in sorted(candidates, key=lambda pair: -pair[1]):
            if entry.worker is None and worker in self._reserved.values():
                continue
            self._reserved[entry.tenant] = worker
            if observed > 0:
                # Retain this evidence even if the probe finds a busy worker
                # or the event feed disappears while awaiting the response.
                self._observe_prefix(entry)
            if await self._busy(worker):
                reason = "busy"
                continue
            # Events can arrive (or expire) while the metrics request is running.
            cached = self._cached(entry, worker)
            if cached is None:
                reason = "unknown_residency"
                continue
            entry.selected = worker
            if cached > 0 and not observed:
                self._observe_prefix(entry)
            return cached
        return reason

    async def _prepare(self, entry, state, deadline, cached) -> str:
        loop = asyncio.get_running_loop()
        cfg = self.settings
        try:
            async with asyncio.timeout_at(deadline):
                worker = entry.worker
                if cached is None:
                    cached = await self._select(entry, state)
                    if isinstance(cached, str):
                        return cached
                    worker = entry.selected or entry.worker
                elif await self._busy(worker):
                    return "busy"
                start = loop.time()
                if start >= deadline:
                    return "timeout"
                estimate = self._cost(len(entry.tokens), cached)
                if estimate is None:
                    return "resident_or_short"
                factor = state.slowdown.get(worker, 1.0)
                if (cfg.mode in ("smart", "shadow") or entry.selected is not None) and (
                    deadline - start < estimate * factor
                ):
                    return "too_late_after_check"
                if cfg.mode == "shadow":
                    return "would_warm"
                state.counts["dispatched"] += 1
                await self._backends[worker].warm(entry.tokens, cache_salt=state.salt)
                self._observe_prefix(entry)
                elapsed = loop.time() - start
                if cfg.mode == "smart":
                    # Learn only from this worker and tenant. Never lower the
                    # configured floor or let a single slow sample dominate.
                    ratio = min(4.0, elapsed / estimate)
                    state.slowdown[worker] = max(1.0, factor + cfg.timing_weight * (ratio - factor))
                state.counts["warm_ms"] += round(1000 * elapsed)
                state.counts["prepared_tokens"] += len(entry.tokens)
                return "completed"
        except TimeoutError:
            return "timeout"
        except Exception:
            # Never include upstream errors, token IDs or customer data in telemetry.
            return "backend_error"

    def cancel(self, tenant: str, handle: str) -> None:
        """Best effort. An engine may already have scheduled the request."""
        entry = self._lookup(tenant, handle)
        if entry is not None:
            entry.selected = None
            if handle in self._jobs:
                self._jobs[handle].cancel()

    def forget(self, tenant: str, handle: str) -> None:
        """Drop this application's reference. Engine KV eviction is independent."""
        if self._lookup(tenant, handle) is not None:
            self._remove(handle)

    def metrics(self, tenant: str) -> dict[str, int]:
        state = self._tenant(tenant)
        return dict(
            state.counts,
            handles=state.handles,
            inflight=int(tenant in self._reserved),
        )

    def aggregate_metrics(self) -> dict[str, int]:
        """Snapshot this controller without looking up or creating any tenant."""
        totals = Counter()
        for state in self._tenants.values():
            totals.update(state.counts)
        return dict(totals, handles=len(self._entries), inflight=len(self._jobs))

    async def drain(self) -> None:
        """Wait for currently scheduled attempts, for shutdown and diagnostics."""
        await asyncio.gather(*tuple(self._jobs.values()), return_exceptions=True)

    async def start(self) -> None:
        """Start event listeners on the serving loop, also done by async context entry."""
        if self._closed:
            raise RuntimeError("controller closed")
        if self.settings.mode != "off":
            for source in self._residency.values():
                await source.start()

    async def healthy(self) -> bool:
        if self._closed:
            return False
        if self.settings.mode == "off":
            return True
        try:
            async with asyncio.timeout(self.settings.timeout_seconds):
                return all(await asyncio.gather(*(b.healthy() for b in self._backends.values())))
        except Exception:
            return False

    async def aclose(self) -> None:
        """Stop accepting work and finish cleanup even if one caller is cancelled."""
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._shutdown())
        await asyncio.shield(self._close_task)

    async def _shutdown(self) -> None:
        for key in list(self._entries):
            self._remove(key)
        await self.drain()
        await asyncio.gather(*(pressure.aclose() for pressure in self._pressure.values()))
        self._tenants.clear()
        # A custom backend can also implement its own residency source.
        resources = {id(r): r for r in (*self._residency.values(), *self._backends.values())}
        await asyncio.gather(*(resource.aclose() for resource in resources.values()))

    async def __aenter__(self) -> "KVCue":
        try:
            await self.start()
        except BaseException:
            await self.aclose()
            raise
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()
