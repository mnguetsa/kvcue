# Python SDK

Embed KVCue in a trusted Python application using `KVCue`, `Settings` and
`VLLMBackend`. If the gateway runs in a different process or language,
use the [HTTP API](api.md).

## Try a hint offline

This example uses a test implementation of the `Backend` protocol.
It registers synthetic history and checks the admission decision without
contacting an inference server.

```python
import asyncio

from kvcue import KVCue, Settings


class IdleWorker:
    async def busy(self):
        return False

    async def warm(self, token_ids, *, cache_salt):
        raise AssertionError("Shadow mode must skip generation")

    async def healthy(self):
        return True

    async def aclose(self):
        pass


async def main():
    settings = Settings(mode="shadow", allowed_hints=("typing", "resume"))
    workers = {"default": IdleWorker()}
    async with KVCue(workers, settings=settings, on_decision=print) as cue:
        handle = cue.register("demo", [42] * 7680)
        print(cue.hint("demo", handle, event="resume", cached_tokens=0))
        await cue.drain()  # Wait only in tests or diagnostics.
        assert cue.metrics("demo")["would_warm"] == 1


asyncio.run(main())
```

Expected output

```text
queued
{'mode': 'shadow', 'event': 'resume', 'tokens': 7680, 'decision': 'would_warm'}
```

The first line reports admission. The second reports the outcome after
checking worker load. See [recipes](recipes.md) for a gateway integration.

## Controller lifecycle

`KVCue(backends, *, settings=None, residency=None, on_decision=None)`

| Argument | Meaning |
| --- | --- |
| `backends` | Nonempty mapping of worker names to `Backend` implementations. The controller owns their lifetime. |
| `settings` | Immutable [Settings](configuration.md). Defaults to `shadow` mode and the `typing` event. |
| `residency` | Optional mapping of the same worker names to cache estimate sources. Each source must match `settings.block_size`. |
| `on_decision` | Optional synchronous callback for each final hint outcome. |

Keep one controller alive on a single asyncio event loop across turns.
The controller stores handles, cache salts, timing estimates and counters
in process memory. A new controller starts empty.

Use `async with` as above or call `await cue.start()` at startup and
`await cue.aclose()` at shutdown. Startup launches configured event
listeners. Shutdown cancels pending attempts, releases stored history
and closes the listeners and backends.

## Automatic cache estimates

For one vLLM worker, start with the standard SDK. The default shadow
mode evaluates hints without generating a warm-up.

```python
from kvcue import KVCue, Settings, VLLMBackend

worker = VLLMBackend("http://127.0.0.1:8000", "Qwen/Qwen3-0.6B")
settings = Settings(mode="shadow", heuristic_enabled=True)
cue = KVCue({"default": worker}, settings=settings, on_decision=print)
```

Call `await cue.start()` once and keep the controller alive across turns.
After registration, send `cue.hint(tenant, handle, event="typing")`.
In smart and shadow modes, `VLLMBackend` can use vLLM's `/metrics` to
[infer likely eviction](automatic-residency.md) on a known worker.
By default, the worker must have computed enough new prompt tokens to
fill its GPU cache once since the background sample. The 60-second
minimum age starts at registration and resets on evidence of reuse
or a successful warm-up. Set `heuristic_enabled=False` to disable this
fallback.

### Optional vLLM events

For prefix estimates and automatic worker selection, install the
[server extra](installation.md) and follow the [vLLM event setup](automatic-residency.md).
Use a private IPC socket per worker serving the same model.

```python
from kvcue import KVCue, VLLMBackend, VLLMEvents

model = "Qwen/Qwen3-0.6B"
workers = {
    "worker_a": VLLMBackend("http://127.0.0.1:8000", model),
    "worker_b": VLLMBackend("http://127.0.0.1:8001", model),
}
events = {
    "worker_a": VLLMEvents("ipc:///run/kvcue/worker-a.sock", topic="kv"),
    "worker_b": VLLMEvents("ipc:///run/kvcue/worker-b.sock", topic="kv"),
}
cue = KVCue(workers, residency=events, on_decision=print)
```

After `await cue.start()`, use `cue.cache_salt(tenant)` for inference from
the first turn. Save `handle = cue.register(tenant, token_ids)` after the
turn and call `cue.hint(tenant, handle, event="typing")` when typing starts.
KVCue estimates cached tokens and checks the workers with the longest
matching prefixes first. In `shadow` mode this example prints decisions
and skips generation.

`VLLMEvents(endpoint, *, topic="kv", block_size=16, max_blocks=65536, stale_seconds=60.0)`
accepts the publisher's exact topic, including `""`. The last two options
bound [index size and freshness](configuration.md#automatic-cache-estimates).
Leave `assume_evicted_after_seconds` unset when using event sources.

## Register and reuse a prefix

### cache_salt

`cue.cache_salt(tenant) -> str`

Pass this private value as `cache_salt` on ordinary inference requests,
starting with the first turn. Warm-ups use the same value automatically.
Keep the salt on the server. Each tenant gets a separate salt for the
lifetime of the controller.

### register

`cue.register(tenant, token_ids, worker=None) -> str`

After an authorized turn finishes, pass the exact prompt token IDs as a
list or tuple of nonnegative integers below `2**31`. Match the target
worker's model, tokenizer and chat template. The input must contain at
least one full block and fit within `max_prefix_tokens`. KVCue copies
complete blocks into memory and returns an opaque handle.

With one worker, KVCue selects it automatically. With several, specify
`worker` to pin the handle. If you omit it, KVCue uses events to choose
a worker or targets `"default"` when no event sources are configured.
Store the handle with the authenticated conversation on the server.
Register a fresh handle when the history or pinned target changes.

### hint

`cue.hint(tenant, handle, *, event="typing", cached_tokens=None, lead_ms=1000) -> str`

Call `hint` when a client signals that a follow-up is likely. It returns
immediately. Submit normal inference through your usual route as soon
as the message arrives, regardless of the decision.

| Argument | Meaning |
| --- | --- |
| `event` | An allowed event name. Include `"resume"` in `allowed_hints` to support reopened chats. |
| `cached_tokens` | Leave as `None` to use KV events or the fallback heuristic. A nonnegative integer overrides detection for a pinned or single worker. Pass `0` only for a known miss. |
| `lead_ms` | Estimated time until submission, an integer from 1 to 60,000 milliseconds. |

### placement

`cue.placement(tenant, handle) -> dict[str, str | int] | None`

Returns the worker selected using event sources and its latest estimate,
for example `{"worker": "worker_a", "cached_tokens": 7680}`. Returns `None`
if no recommendation or current estimate is available. A heuristic
decision alone cannot supply an exact prefix length or select a worker.
The lookup is synchronous and never waits for a check or warm-up.
To reuse a prefix, the gateway must send the real request to the same
worker with matching tokens and salt. Keep a fallback route available.

## Hint decisions

`queued` schedules asynchronous work. Other return values are final
decisions. A queued check can still skip preparation after inspecting
cache evidence and load. Use [admission settings](configuration.md) to tune thresholds.

| Immediate return | Meaning |
| --- | --- |
| `off` | Hints are disabled. |
| `ignored_event` | The event is outside the configured list. |
| `unknown` | The handle is missing, expired or belongs to another tenant. |
| `short_history` | The full-block prefix is below the minimum history length. |
| `unknown_residency` | No applicable estimate or insufficient evidence to schedule a cache check. |
| `resident_or_short` | Too few tokens or too small a fraction of the history are missing. |
| `too_late` | Estimated preparation time exceeds the current budget. |
| `duplicate` | This handle has pending work or is cooling down. |
| `capacity` | A tenant, worker or global concurrency limit is active. |
| `rate_limited` | This tenant exhausted its rolling admission budget. |
| `queued` | The controller scheduled a worker check. |

| Outcome after `queued` | Meaning |
| --- | --- |
| `unknown_residency` | Available evidence cannot establish how much is cached or that eviction is likely. |
| `resident_or_short` | The estimated missing prefix falls below a configured threshold. |
| `capacity` | Other attempts have reserved all workers with usable estimates. |
| `would_warm` | Shadow mode passed the checks and skipped generation. |
| `busy` | KVCue could not find a worker it could verify as idle. |
| `too_late_after_check` | After the load check, the remaining time was too short. |
| `completed` | The warm-up finished. Inspect the next inference request to confirm actual reuse. |
| `timeout` | The deadline passed or the backend reported a timeout. |
| `cancelled` | A pending attempt was cancelled. |
| `backend_error` | The backend raised an error. |

`on_decision` receives a dictionary with `mode`, `event`, `tokens` and
`decision`. An unrecognized event appears as `other`. The token count is
`None` if KVCue skipped the prefix lookup or found no matching handle.
Keep the callback fast because it runs on the event loop. Callback
exceptions increment `log_errors` without changing the decision.

## Cancellation, metrics and shutdown

| Call | Behavior |
| --- | --- |
| `cue.cancel(tenant, handle)` | Request cancellation of pending work. The handle and cooldown remain. Inference may already be running. |
| `cue.forget(tenant, handle)` | Remove local history, release registration capacity and cancel pending work. The worker manages KV eviction separately. |
| `cue.metrics(tenant)` | Return a dictionary of tenant counters and current `handles` and `inflight` counts. A missing counter means zero. |
| `cue.aggregate_metrics()` | Return combined counts across tenants for trusted monitoring. |
| `await cue.healthy()` | Check all workers within `timeout_seconds`. An open controller in `off` mode skips checks and returns `True`. A closed controller returns `False`. |
| `await cue.drain()` | Wait for attempts currently scheduled. Use only in diagnostics and tests. |
| `await cue.aclose()` | Shut down the controller. Repeated calls wait for the same cleanup. |

Cancellation and forgetting ignore unknown or foreign handles.
`ValueError` indicates invalid settings, names, token data or arguments.
`OverflowError` indicates exhausted tenant or registration capacity.
Operations that create or look up tenant state raise `RuntimeError` after
shutdown. Keep these failures separate from the normal inference path.

## vLLM connector

`VLLMBackend(base_url, model, *, api_key=None, timeout=3.0, transport=None)`

Use an HTTPS worker origin or loopback HTTP address and the served model
name. Provide an optional worker bearer credential via `api_key`. The
per-call timeout is in seconds, greater than zero and at most 60.
Tests can supply an `httpx.AsyncBaseTransport` through `transport`.

```python
import asyncio
import os

from kvcue import KVCue, VLLMBackend


async def check_worker():
    worker = VLLMBackend(
        "http://127.0.0.1:8000",
        "Qwen/Qwen3-0.6B",
        api_key=os.getenv("VLLM_API_KEY"),
    )
    async with KVCue({"default": worker}) as cue:
        print("Worker ready:", await cue.healthy())


asyncio.run(check_worker())
```

The connector checks `/health` and reads running and waiting request
gauges from `/metrics`. Only matching, all-zero gauges establish idle
status. With the heuristic enabled, KVCue also samples `/metrics` in the
background after eligible registrations, batching them by worker.
A warm-up sends the registered prefix plus one dummy suffix token
to `/v1/completions`, requests one output token and discards it. Allow
space for both extra tokens in the model context.

## Custom backends

Implement the four async methods of the `Backend` protocol for each
direct inference destination. The offline example shows the interface.
The metrics heuristic is specific to `VLLMBackend`. For other backends,
provide a trusted estimate or a custom `Residency` source.

| Method | Contract |
| --- | --- |
| `busy() -> bool` | Return `False` only when safe to prepare. Return `True` if load is unknown. |
| `warm(token_ids, *, cache_salt) -> None` | Prepare the supplied tuple of complete blocks under the tenant's salt. Return on completion or raise on failure. |
| `healthy() -> bool` | Report readiness for this worker. |
| `aclose() -> None` | Close clients and release resources. |

Use nonblocking I/O and let cancellation propagate. For a live worker,
[verify vLLM cache reuse](verification.md) before
[measuring the effect on latency](benchmarking.md).

For a custom `Residency` source, expose `block_size`, async `start()` and
`aclose()`, and synchronous `estimate(token_ids, *, cache_salt)`. Read
local state only. Return the length of the contiguous cached prefix in
tokens, rounded down to whole blocks. Scope matches to the supplied salt
and return `None` for unknown residency.
