# Configuration

Start with `kvcue init`. Edit the resulting `kvcue.toml`, run `kvcue check`,
then restart the service. In the [Python SDK](sdk.md), pass the fields
from `[settings]` to `Settings(...)` when constructing your controller.

## Service configuration

This minimal file checks hints against an existing local vLLM worker.
The application supplies the token through `KVCUE_APP_TOKEN`.

```toml
[settings]
mode = "shadow"
allowed_hints = ["typing", "resume"]

[tenants]
demo = "KVCUE_APP_TOKEN"

[workers.default]
base_url = "http://127.0.0.1:8000"
model = "Qwen/Qwen3-0.6B"

[observability]
decision_log = "text"
```

The [full template](https://github.com/mnguetsa/kvcue/blob/main/src/kvcue/default.toml)
includes the resource limits and optional settings. Unknown tables or
setting names cause a configuration error.

### Tenants and workers

- **`[tenants]`** maps each tenant name to an environment variable
  containing a distinct bearer token of at least 32 ASCII characters.
  Supply at least one tenant and stay within `max_tenants`.
- **`[workers.<name>]`** defines one directly addressable worker. Give it
  a `base_url` and the name of the served `model`. Use HTTPS outside
  loopback. A trailing `/v1` is optional. Without KV events, specify
  the worker at registration or configure a worker named `default`.
- **`api_key_env`** optionally names the environment variable containing
  the worker's bearer credential. Use a separate credential from the
  application and monitoring tokens.

Tenant, worker and hint names accept 1–64 ASCII letters, digits,
underscores or hyphens. Use uppercase environment variable names such
as `VLLM_API_KEY`. Keep secret values outside the file.

See the [two-worker configuration](multi-worker.md#configure-the-http-service)
for a complete example with named vLLM endpoints.

### Automatic cache estimates

To send hints with just a handle and event, [enable KV events in vLLM](automatic-residency.md).
Give every worker a distinct direct `base_url` and a separate socket.
Add these keys to each worker table.

```toml
kv_events_endpoint = "ipc:///run/kvcue/worker-a.sock"
kv_events_topic = "kv"
```

Use an absolute path in a private directory accessible to KVCue and the
worker. The stream contains prompt token IDs and tenant salts. Match the
publisher's topic exactly. KVCue defaults to `"kv"` and accepts `""`.
All workers must serve the same model and publish events. In `[settings]`,
match `block_size` to the workers and omit `assume_evicted_after_seconds`.

Optional limits apply to each worker's in-memory index.

```toml
[residency]
max_blocks_per_worker = 65536
stale_seconds = 60
```

By default, KVCue tracks up to 65,536 entries per worker. Estimates expire
after 60 seconds without fresh GPU events. Exceeding capacity invalidates
the index. KVCue skips preparation if no worker has a usable estimate.

### Observability

| Key in `[observability]` | Default if omitted | Behavior |
| --- | --- | --- |
| `decision_log` | `"off"` | Choose `"text"` or `"json"` for final decisions on stdout. The generated template selects `"text"`. |
| `metrics_token_env` | Unset | Enable `GET /metrics` by naming a separate environment variable with a read-only bearer token of at least 32 characters. |

See [monitoring](monitoring.md) for log examples and Prometheus setup.

## Admission modes

| `mode` | When a hint arrives | Can generate a warm-up? |
| --- | --- | --- |
| `shadow` (default) | Apply smart eligibility and load checks. Record `would_warm` if all pass. | No |
| `smart` | Check history, estimated missing tokens, available time and load. Learn timing from successful attempts. | Yes |
| `active` | Require an automatic or explicit estimate and use fixed missing-token and timing thresholds. Skip history length, missing fraction and learned timing checks. | Yes |
| `off` | Return `off` before looking up the handle or contacting a worker. | No |

`allowed_hints` controls which events qualify. The SDK and an omitted
setting allow only `typing`. The generated file also allows `resume`.
To support a custom event, include it in this list and send the same
name from the trusted gateway. An empty list disables all hint events.

## History and cache thresholds

With the defaults, smart mode needs **at least 4,096 registered tokens**,
**at least 4,096 missing tokens** and **at least half the history missing**.
All three tests must pass.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `block_size` | 16 | Match the engine's cache block size. Registration drops incomplete trailing blocks. |
| `min_history_tokens` | 4,096 | Minimum full-block history in smart and shadow modes. |
| `min_missing_tokens` | 4,096 | Minimum missing tokens in every enabled mode. |
| `min_missing_fraction` | 0.5 | Minimum missing share in smart and shadow modes, between 0 and 1 inclusive. |
| `assume_evicted_after_seconds` | Unset | Without KV events, smart or shadow mode can assume a full miss once the registration reaches this age and the estimate is unknown. Must be shorter than `ttl_seconds`. |

Omit `cached_tokens` to use KV events. With a pinned or single worker,
the gateway can override detection with a trusted estimate. Use `0` only
for a known miss. Without an estimate or age assumption, KVCue records
`unknown_residency` and skips preparation.

| Registered tokens | Cached tokens | Missing tokens | Default smart history and cache checks |
| ---: | ---: | ---: | --- |
| 2,048 | 0 | 2,048 | `short_history` |
| 8,192 | 6,144 | 2,048 | `resident_or_short` |
| 8,192 | 4,096 | 4,096 | Eligible |
| 32,768 | 24,576 | 8,192 | `resident_or_short` |

To try the 7,680-token history cutoff used in the [benchmarks](benchmarking.md),
edit the existing `[settings]` table. Evaluate in shadow mode before
switching to smart mode.

```toml
[settings]
mode = "shadow"
allowed_hints = ["typing", "resume"]
min_history_tokens = 7680
min_missing_tokens = 4096
min_missing_fraction = 0.5
```

## Timing and adaptation

The initial estimate in milliseconds is
`setup_ms + ms_per_token × missing_tokens`. For 4,096 missing tokens,
the default estimate is **161.44 ms**, so 100 ms of notice is too late.
The budget is the shortest of the hint's `lead_ms`, the remaining handle
lifetime and `timeout_seconds`, converted to a common unit.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `setup_ms` | 100 | Fixed preparation overhead in milliseconds. |
| `ms_per_token` | 0.015 | Additional milliseconds per missing token. |
| `timing_weight` | 0.25 | Weight of a new timing sample, between 0 and 1 inclusive. Zero disables learning. |
| `timeout_seconds` | 3 | Upper bound on a preparation attempt, including the worker check. Also bounds health checks. Maximum 60 seconds. |

Smart mode keeps a separate multiplier for each tenant and worker. It
starts at 1. After each successful warm-up, KVCue blends the old multiplier
with the observed duration divided by the initial estimate. The sample
ratio is capped at 4 and the multiplier stays at least 1.

With an explicit estimate, KVCue can reject a hint immediately as `too_late`.
Smart and shadow modes check the remaining time after reading worker load,
as does active mode with automatic estimates. A hint can therefore return
`queued` and later finish as `too_late_after_check`. Shadow mode collects
no warm-up timings.

## Capacity and lifetime

These settings bound the controller's in-memory state and queued work.
The inference engine manages KV storage separately.

| Setting | Default | Limit |
| --- | ---: | --- |
| `max_prefix_tokens` | 32,768 | Input tokens per registration, before dropping an incomplete block. Allow room in the engine context for the warm-up suffix and output. |
| `max_stored_tokens` | 1,048,576 | Total registered full-block tokens. |
| `tokens_per_tenant` | 262,144 | Registered full-block tokens per tenant. |
| `max_handles` | 1,024 | Total registered prefixes. |
| `handles_per_tenant` | 128 | Registered prefixes per tenant. |
| `max_tenants` | 128 | Distinct tenants held by the controller. |
| `ttl_seconds` | 900 | Lifetime from registration. Expiry removes the handle and cancels pending work. |
| `cooldown_seconds` | 15 | Minimum gap between admitted attempts for the same handle. |
| `max_inflight` | 4 | Concurrent checks and warm-ups. Each tenant and each worker can have at most one in flight. |
| `per_tenant_per_minute` | 30 | Admitted attempts per tenant in a rolling 60-second window. |

Counts and whole-second limits must be positive integers. Timing durations
and per-token costs accept positive finite numbers. Keep `block_size` ≤
`min_missing_tokens` ≤ `max_prefix_tokens`. In smart and shadow modes,
`min_history_tokens` must also fit within `max_prefix_tokens`. Both
token storage budgets must accommodate at least one maximum-length prefix.

See [SDK decisions](sdk.md#hint-decisions) to diagnose skipped requests,
or [deployment](deployment.md) to plan capacity and rollout.
