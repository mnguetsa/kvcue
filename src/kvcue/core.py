"""Bounded speculation for a trusted application on one asyncio event loop."""

import asyncio
import math
import re
import secrets
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol


class Backend(Protocol):
    """One direct destination. Return busy if load information is unavailable."""

    async def busy(self) -> bool: ...

    async def warm(self, token_ids: tuple[int, ...], *, cache_salt: str) -> None: ...

    async def healthy(self) -> bool: ...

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
            if key in ("min_missing_fraction", "timing_weight"):
                if type(value) not in (int, float) or not 0 <= value <= 1:
                    raise ValueError(f"{key} must be in [0, 1]")
                continue
            if key in ("timeout_seconds", "setup_ms", "ms_per_token"):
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
    worker: str
    tokens: tuple[int, ...]
    registered_at: float
    expires: float
    timer: asyncio.TimerHandle
    retry_at: float = 0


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
        on_decision: Callable[[dict[str, str | int | None]], None] | None = None,
    ) -> None:
        if not backends:
            raise ValueError("configure at least one backend")
        for worker in backends:
            _name(worker)
        self.settings = settings or Settings()
        self._on_decision = on_decision
        self._backends = dict(backends)
        self._tenants: dict[str, _Tenant] = {}
        self._entries: dict[str, _Prefix] = {}
        self._jobs: dict[str, asyncio.Task] = {}
        self._reserved: set[tuple[str, str]] = set()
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

    def register(self, tenant: str, token_ids: Sequence[int], worker: str = "default") -> str:
        """Register a completed prompt, dropping any trailing incomplete block."""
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
        self._entries[key] = _Prefix(
            tenant, worker, tuple(token_ids[:size]), registered_at, expires, timer
        )
        self._stored += size
        state.stored += size
        state.handles += 1
        state.counts["registered"] += 1
        return key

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

        state.counts["hints"] += 1
        tokens = None

        def decide(reason: str) -> str:
            state.counts[reason] += 1
            if self._on_decision is not None:
                # Only operator-configured event names may leave the controller.
                record = {
                    "mode": cfg.mode,
                    "event": event if event in cfg.allowed_hints else "other",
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
        if event not in cfg.allowed_hints:
            return decide("ignored_event")
        entry = self._lookup(tenant, handle)
        if entry is None:
            return decide("unknown")
        tokens = len(entry.tokens)
        loop = asyncio.get_running_loop()
        now = loop.time()
        smart = cfg.mode in ("shadow", "smart")
        if smart and tokens < cfg.min_history_tokens:
            return decide("short_history")
        if cached_tokens is None:
            threshold = cfg.assume_evicted_after_seconds
            if not smart or threshold is None or now < entry.registered_at + threshold:
                return decide("unknown_residency")
            state.counts["estimated_eviction"] += 1
            cached_tokens = 0
        missing = tokens - cached_tokens
        if missing < cfg.min_missing_tokens or (
            smart and missing < cfg.min_missing_fraction * tokens
        ):
            return decide("resident_or_short")
        estimate = (cfg.setup_ms + cfg.ms_per_token * missing) / 1000
        budget = min(lead_ms / 1000, entry.expires - now, cfg.timeout_seconds)
        if budget < estimate * state.slowdown.get(entry.worker, 1.0):
            return decide("too_late")
        if handle in self._jobs or entry.retry_at > now:
            return decide("duplicate")
        if len(self._jobs) >= cfg.max_inflight or any(
            t == tenant or w == entry.worker for t, w in self._reserved
        ):
            return decide("capacity")
        while state.recent and state.recent[0] + 60 <= now:
            state.recent.popleft()
        if len(state.recent) >= cfg.per_tenant_per_minute:
            return decide("rate_limited")
        state.recent.append(now)
        entry.retry_at = now + cfg.cooldown_seconds
        reservation = (tenant, entry.worker)
        self._reserved.add(reservation)
        task = loop.create_task(self._prepare(entry, state, now + budget, estimate))
        self._jobs[handle] = task

        def release(done):
            self._jobs.pop(handle, None)
            self._reserved.discard(reservation)
            decide("cancelled" if done.cancelled() else done.result())

        # A task cancelled before first execution never reaches a finally block.
        task.add_done_callback(release)
        state.counts["queued"] += 1
        return "queued"

    async def _prepare(self, entry, state, deadline, estimate) -> str:
        backend = self._backends[entry.worker]
        loop = asyncio.get_running_loop()
        cfg = self.settings
        try:
            async with asyncio.timeout_at(deadline):
                if await backend.busy() is not False:
                    return "busy"
                start = loop.time()
                factor = state.slowdown.get(entry.worker, 1.0)
                if start >= deadline:
                    return "timeout"
                if cfg.mode in ("smart", "shadow") and deadline - start < estimate * factor:
                    return "too_late_after_check"
                if cfg.mode == "shadow":
                    return "would_warm"
                state.counts["dispatched"] += 1
                await backend.warm(entry.tokens, cache_salt=state.salt)
                elapsed = loop.time() - start
                if cfg.mode == "smart":
                    # Learn only from this worker and tenant. Never lower the
                    # configured floor or let a single slow sample dominate.
                    ratio = min(4.0, elapsed / estimate)
                    state.slowdown[entry.worker] = max(
                        1.0, factor + cfg.timing_weight * (ratio - factor)
                    )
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
        if self._lookup(tenant, handle) is not None and handle in self._jobs:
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
            inflight=sum(t == tenant for t, _ in self._reserved),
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
        self._tenants.clear()
        await asyncio.gather(*(b.aclose() for b in self._backends.values()))

    async def __aenter__(self) -> "KVCue":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()
