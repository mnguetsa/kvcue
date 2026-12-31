"""Run python tools/live_sdk.py with the installed wheel and two idle staging workers.

Serve Qwen/Qwen3-0.6B on loopback ports 8000 and 8001 with prefix caching,
prompt token details, 16-token blocks and at least 8,194 context tokens. Set
VLLM_API_KEY if needed. Sends real completions with fresh controller salts,
including one deliberately unknown model. No resets or event subscriptions.
Redirect stdout for a single JSON report. Any failed case exits nonzero.

Live counterparts of tests/test_core.py, tests/test_smart.py and tests/test_vllm.py.
The metrics heuristic, KV events and sustained load need separate runs.
"""

import asyncio
import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from importlib.metadata import version

import httpx

from kvcue import KVCue, Settings, VLLMBackend

MODEL = "Qwen/Qwen3-0.6B"
PORT = int(os.getenv("LIVE_WORKER_PORT", "8000"))
ORIGINS = {"default": f"http://127.0.0.1:{PORT}", "b": f"http://127.0.0.1:{PORT + 1}"}
PREFIX = tuple(range(1000, 5096))


class Failed(Exception):
    """Only fixed check names are safe to report."""


class Traffic(httpx.AsyncHTTPTransport):
    """Count SDK requests independently of the controller's counters."""

    def __init__(self):
        super().__init__(trust_env=False)
        self.calls = Counter()

    async def handle_async_request(self, request):
        self.calls[request.url.path] += 1
        return await super().handle_async_request(request)


class Case:
    def __init__(self, client, name):
        self.client = client
        self.records = []
        self.report = {"case": name, "checks": [], "demand": [], "pass": False}

    def check(self, label, ok):
        if not ok:
            raise Failed(label)
        self.report["checks"].append(label)

    def rejects(self, label, error, call, *args, **kwargs):
        try:
            call(*args, **kwargs)
        except error:
            self.check(label, True)
        else:
            raise Failed(label)

    @asynccontextmanager
    async def controller(self, *, single=False, broken_log=False, bad_model=False, **settings):
        cfg = Settings(heuristic_enabled=False, **settings)
        self.report["settings"] = {"heuristic_enabled": False, **settings}
        traffic = {name: Traffic() for name in ORIGINS if not single or name == "default"}
        self.report["sdk_requests"] = {name: t.calls for name, t in traffic.items()}
        workers = {
            name: VLLMBackend(
                ORIGINS[name],
                "kvcue-invalid-model" if bad_model else MODEL,
                api_key=os.getenv("VLLM_API_KEY") or None,
                timeout=10,
                transport=t,
            )
            for name, t in traffic.items()
        }

        def observe(record):
            self.records.append(record)
            if broken_log:
                raise OSError("intentional callback error")

        async with KVCue(workers, settings=cfg, on_decision=observe) as cue:
            self.cue = cue
            try:
                yield cue
                await cue.drain()
                metrics = cue.aggregate_metrics()
                self.check("no reservations", metrics["inflight"] == 0)
                self.check("one callback per hint", len(self.records) == metrics.get("hints", 0))
                self.check(
                    "callback schema",
                    all(set(r) == {"mode", "event", "tokens", "decision"} for r in self.records),
                )
                posts = sum(t.calls["/v1/completions"] for t in traffic.values())
                self.check("dispatch count", posts == metrics.get("dispatched", 0))
                if cfg.mode == "off":
                    self.check("no worker traffic", not any(t.calls for t in traffic.values()))
            finally:
                self.report["metrics"] = cue.aggregate_metrics()

    def hint(self, handle, expected, *, tenant="a", cached=0, lead=3000, event="typing"):
        result = self.cue.hint(tenant, handle, cached_tokens=cached, lead_ms=lead, event=event)
        self.check(expected, result == expected)

    async def outcome(self, expected):
        await self.cue.drain()
        self.check(expected, self.records and self.records[-1]["decision"] == expected)

    async def demand(self, worker, expected, *, tenant="a", prefix=PREFIX):
        """Check reuse with an independent HTTP client and a different suffix."""
        result = await self.client.post(
            ORIGINS[worker] + "/v1/completions",
            json={
                "model": MODEL,
                "prompt": [*prefix, 1],
                "cache_salt": self.cue.cache_salt(tenant),
                "add_special_tokens": False,
                "max_tokens": 1,
                "temperature": 0,
            },
        )
        self.check("demand HTTP 200", result.status_code == 200)
        body = result.json()
        usage = body["usage"]
        self.check(
            "completion usage",
            usage["prompt_tokens"] == len(prefix) + 1
            and usage["completion_tokens"] == 1
            and len(body["choices"]) == 1
            and body["choices"][0]["finish_reason"] in ("length", "stop"),
        )
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        self.check("cache telemetry", type(cached) is int)
        self.report["demand"].append(
            dict(worker=worker, tenant=tenant, tokens=len(prefix), expected=expected, cached=cached)
        )
        self.check("cached tokens", cached == expected)


async def smart(c):
    async with c.controller(mode="smart", allowed_hints=("typing", "resume"), block_size=16) as cue:
        self_salt = cue.cache_salt("a")
        c.check("healthy", await cue.healthy())
        c.check("stable private salt", self_salt == cue.cache_salt("a") != cue.cache_salt("b"))
        data = [*PREFIX, 2, 3, 4]
        key = cue.register("a", data)
        data[0] += 1
        c.hint(key, "unknown", tenant="b")
        c.hint(key, "ignored_event", event="unlisted")
        c.check(
            "event redaction",
            c.records[-1]
            == dict(mode="smart", event="other", tokens=None, decision="ignored_event"),
        )
        c.hint(key, "unknown_residency", cached=None)
        c.hint(key, "resident_or_short", cached=16)
        c.hint(key, "resident_or_short", cached=4112)
        c.hint(key, "too_late", lead=161)
        c.hint(key, "queued", event="resume")
        cue.cancel("b", key)
        cue.forget("b", key)
        await c.outcome("completed")
        c.check(
            "full blocks only",
            c.records[-1] == dict(mode="smart", event="resume", tokens=4096, decision="completed")
            and cue.metrics("a")["prepared_tokens"] == 4096,
        )
        c.check("manual has no placement", cue.placement("a", key) is None)
        await c.demand("default", 4096)
        await c.demand("default", 4080, prefix=(*PREFIX[:-1], 12))
        await c.demand("default", 0, prefix=(12, *PREFIX[1:]))
        await c.demand("default", 0, tenant="b")
        await c.demand("b", 0)


async def partial(c):
    async with c.controller(
        mode="smart", min_history_tokens=8192, min_missing_tokens=2048, min_missing_fraction=0.5
    ) as cue:
        longer = PREFIX * 2
        c.hint(cue.register("a", PREFIX), "short_history")
        await c.demand("b", 0)
        key = cue.register("a", longer, "b")
        c.hint(key, "resident_or_short", cached=4112)
        c.hint(key, "queued", cached=4096)
        await c.outcome("completed")
        await c.demand("b", 8192, prefix=longer)
        await c.demand("default", 0, prefix=longer)


async def active(c):
    async with c.controller(
        mode="active", min_history_tokens=8192, min_missing_tokens=16, min_missing_fraction=1
    ) as cue:
        key = cue.register("a", PREFIX, "b")
        c.hint(key, "unknown_residency", cached=None)
        c.hint(key, "resident_or_short", cached=4081)
        # Overestimate cache residency on a cold worker. Active still sends the full prefix.
        c.hint(key, "queued", cached=4080)
        await c.outcome("completed")
        await c.demand("b", 4096)
        # A stale miss estimate can cause redundant preparation on a hot worker.
        c.hint(cue.register("a", PREFIX, "b"), "queued")
        await c.outcome("completed")
        c.check("second dispatch", cue.metrics("a")["completed"] == 2)
        await c.demand("b", 4096)


async def dry_run(c, mode):
    async with c.controller(mode=mode, single=True, broken_log=True) as cue:
        c.check("healthy", await cue.healthy())
        key = cue.register("a", PREFIX)
        c.hint(key, "off" if mode == "off" else "queued")
        await c.outcome("off" if mode == "off" else "would_warm")
        c.check("callback error isolated", cue.metrics("a")["log_errors"] == 1)
        await c.demand("default", 0)


async def age(c):
    async with c.controller(
        mode="smart", assume_evicted_after_seconds=1, ttl_seconds=15, single=True
    ) as cue:
        key = cue.register("a", PREFIX)
        c.hint(key, "unknown_residency", cached=None)
        await asyncio.sleep(1.05)
        c.hint(key, "resident_or_short", cached=4096)
        c.hint(key, "queued", cached=None)
        await c.outcome("completed")
        c.check("age counter", cue.metrics("a")["estimated_eviction"] == 1)
        await c.demand("default", 4096)


async def timing(c, weight):
    # A 0.5 ms estimate is deliberately below a real 4K prefill. At weight 1 the
    # capped estimate becomes 2 ms. Test admission synchronously, then cancel.
    async with c.controller(
        mode="smart", setup_ms=0.25, ms_per_token=0.25 / 4096, timing_weight=weight
    ) as cue:
        c.hint(cue.register("a", PREFIX), "queued")
        await c.outcome("completed")
        c.check("slow sample", cue.metrics("a")["warm_ms"] >= 2)
        key = cue.register("a", PREFIX)
        c.hint(key, "too_late" if weight else "queued", lead=1)
        cue.cancel("a", key)
        await cue.drain()
        peer = cue.register("a", PREFIX, "b")
        other = cue.register("b", PREFIX)
        c.hint(peer, "queued", lead=1)
        c.hint(other, "queued", tenant="b", lead=1)
        cue.cancel("a", peer)
        cue.cancel("b", other)
        await c.outcome("cancelled")
        c.check("independent timing", cue.aggregate_metrics()["cancelled"] == 3 - weight)


async def deadline(c):
    async with c.controller(mode="smart", setup_ms=488, ms_per_token=0.125) as cue:
        key = cue.register("a", PREFIX)
        c.hint(key, "too_late", lead=999)
        c.hint(key, "queued", lead=1000)
        await c.outcome("too_late_after_check")
        await c.demand("default", 0)


async def failure(c, expected):
    options = (
        dict(timeout_seconds=0.0001, setup_ms=0.001, ms_per_token=0.000001)
        if expected == "timeout"
        else dict(bad_model=True)
    )
    async with c.controller(mode="active", single=True, **options) as cue:
        c.hint(cue.register("a", PREFIX), "queued")
        await c.outcome(expected)
        await c.demand("default", 0)


async def capacity(c):
    async with c.controller(mode="smart", max_inflight=2, per_tenant_per_minute=1) as cue:
        first = cue.register("a", PREFIX)
        second = cue.register("b", PREFIX, "b")
        c.hint(first, "queued")
        c.hint(first, "duplicate")
        c.hint(cue.register("a", PREFIX, "b"), "capacity")
        c.hint(cue.register("b", PREFIX), "capacity", tenant="b")
        c.hint(second, "queued", tenant="b")
        c.check("both workers reserved", cue.aggregate_metrics()["inflight"] == 2)
        cue.cancel("a", first)
        cue.forget("b", second)
        await c.outcome("cancelled")
        c.check("two cancellations", cue.aggregate_metrics()["cancelled"] == 2)
        c.hint(first, "duplicate")
        c.hint(second, "unknown", tenant="b")
        c.hint(cue.register("a", PREFIX), "rate_limited")
        c.check("forget released handle", cue.metrics("b")["handles"] == 1)
        await c.demand("default", 0)
        await c.demand("b", 0, tenant="b")


async def lifecycle(c):
    async with c.controller(mode="shadow", max_inflight=1, cooldown_seconds=1) as cue:
        first = cue.register("a", PREFIX)
        second = cue.register("b", PREFIX, "b")
        c.hint(first, "queued")
        c.hint(second, "capacity", tenant="b")
        await c.outcome("would_warm")
        c.hint(first, "duplicate")
        c.hint(second, "queued", tenant="b")
        await c.outcome("would_warm")
        await asyncio.sleep(1.05)
        c.hint(first, "queued")
        await c.outcome("would_warm")
    await cue.aclose()
    c.check("closed", not await cue.healthy() and cue.aggregate_metrics()["handles"] == 0)
    c.rejects("closed hints", RuntimeError, cue.hint, "a", first)
    c.rejects("closed salts", RuntimeError, cue.cache_salt, "a")


async def expiry(c):
    async with c.controller(mode="shadow", ttl_seconds=1, setup_ms=1001) as cue:
        first = cue.register("a", PREFIX)
        cue.register("b", PREFIX)
        c.hint(first, "too_late")
        await asyncio.sleep(1.05)
        c.hint(first, "unknown")
        c.check("timer released both", cue.aggregate_metrics()["handles"] == 0)


async def bounds(c, limit):
    value = 4096 if "tokens" in limit else 1
    tenant = "a" if "per_tenant" in limit else "b"
    async with c.controller(mode="smart", max_prefix_tokens=4096, **{limit: value}) as cue:
        key = cue.register("a", PREFIX)
        c.rejects(limit, OverflowError, cue.register, tenant, PREFIX)
        c.check("limit counter", cue.metrics(tenant)["registration_limit"] == 1)
        cue.forget("a", key)
        c.check("reclaimed capacity", cue.register(tenant, PREFIX) != key)


async def invalid(c):
    async with c.controller(mode="smart", max_tenants=1, max_prefix_tokens=4096) as cue:
        key = cue.register("a", PREFIX)
        c.rejects("max_tenants", OverflowError, cue.cache_salt, "b")
        c.rejects("max_prefix_tokens", ValueError, cue.register, "a", (*PREFIX, 0))
        c.rejects("short block", ValueError, cue.register, "a", PREFIX[:15])
        c.rejects("bad token", ValueError, cue.register, "a", [True] * 16)
        c.rejects("unknown worker", ValueError, cue.register, "a", PREFIX, "missing")
        c.rejects("negative estimate", ValueError, cue.hint, "a", key, cached_tokens=-1)
        c.rejects("boolean estimate", ValueError, cue.hint, "a", key, cached_tokens=True)
        for lead in (0, 60001):
            c.rejects("invalid lead", ValueError, cue.hint, "a", key, lead_ms=lead)


async def main():
    key = os.getenv("VLLM_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    cases = []
    async with httpx.AsyncClient(headers=headers, timeout=10, trust_env=False) as client:

        async def run(test, *args):
            case = Case(client, "_".join([test.__name__, *map(str, args)]))
            cases.append(case.report)
            try:
                await test(case, *args)
                case.report["pass"] = True
            except Failed as exc:
                case.report["failed_check"] = str(exc)
            except Exception as exc:
                case.report["error"] = type(exc).__name__

        for test in (smart, partial, active, age, deadline, capacity, lifecycle, expiry, invalid):
            await run(test)
        for mode in ("shadow", "off"):
            await run(dry_run, mode)
        for weight in (0, 1):
            await run(timing, weight)
        for decision in ("timeout", "backend_error"):
            await run(failure, decision)
        for limit in (
            "max_handles",
            "handles_per_tenant",
            "max_stored_tokens",
            "tokens_per_tenant",
        ):
            await run(bounds, limit)

    passed = sum(case["pass"] for case in cases)
    report = {"kvcue": version("kvcue"), "model": MODEL, "passed": passed, "cases": cases}
    report["pass"] = passed == len(cases)
    print(json.dumps(report))
    return int(not report["pass"])


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
