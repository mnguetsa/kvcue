# Automatic cache detection

**Start without a socket.** The default setup uses the vLLM worker's HTTP
metrics to estimate whether a long conversation has probably left the GPU cache.
Enable **KV events** for a more precise estimate of how many tokens remain
on each worker.

Your app backend registers a prompt once per turn and saves the returned handle.
When typing starts, it sends the same [hint](api.md#send-a-typing-hint) in both setups.

```json
{"handle": "<returned-handle>", "event": "typing"}
```

| Setup | What KVCue can tell | When to use it |
| --- | --- | --- |
| [Default heuristic](#default-heuristic) | Whether enough time and new work have passed to make eviction likely | One worker, or your router already knows the target |
| [Optional KV events](#enable-kv-events) | The length of the matching prefix observed on each worker | You need partial-hit estimates or want KVCue to recommend a worker |
| [Explicit estimate](api.md#hint-fields-and-decisions) | The number of cached tokens your backend reports | Your gateway already tracks the chosen worker's cache |

A trusted `cached_tokens` value takes priority for a known worker. If you
omit it, KVCue uses reliable events first, then the heuristic if eligible.
Use `0` only for a known miss. Normal inference never waits for a decision.

## Default heuristic

Follow the [quickstart](quickstart.md) with prefix caching enabled.
Leave `kv_events_endpoint` and `kv_events_topic` out of `kvcue.toml`.
For one vLLM worker, you only need its direct URL, model, access to
`/metrics` and the usual [service credentials](configuration.md#tenants-and-workers).
With multiple workers, pin the handle to the intended worker at registration
or configure a worker named `default`. Aggregate metrics cannot locate a chat.

`kvcue init` creates a configuration in **shadow mode**. In this mode the
service records `would_warm` when a hint qualifies and makes no generation
request. Set `mode = "smart"` under
`[settings]` and restart KVCue to allow warm-ups after [validation](verification.md).

### How it works

The heuristic uses two signals together. These are configurable starting
points for a pilot.

1. **Time.** At least 60 seconds must have passed since registration.
   A positive cached-token estimate seen on a hint or a successful warm-up
   restarts the observation window. Keep the handle between turns. Registering
   again when typing starts resets the clock.
2. **Work on that worker.** Since the first measurement, the worker must
   have computed at least as many new prompt tokens as its GPU cache can hold.
   An old chat on a quiet worker can stay cached, so time alone is insufficient.

KVCue takes a background reading after eligible registrations. Registrations
on the same worker share a reading, normally within five seconds. The
next eligible hint reuses the `/metrics` request that checks worker load.
There is no continuous polling. KVCue compares the increase in
[computed prefill tokens](https://docs.vllm.ai/en/stable/usage/metrics/)
with [the worker's capacity](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/cache.py).

```text
new prompt tokens = current computed token counter − baseline counter
cache turnovers   = new prompt tokens / GPU cache capacity in tokens
```

For example, consider a 7,680-token chat on an idle worker that holds
65,536 tokens. Assume there is enough time for a warm-up.

| Age | New prompt tokens | Smart mode decision |
| ---: | ---: | --- |
| 30 seconds | 90,000 | Skip. The chat is too recent. |
| 90 seconds | 8,000 | Skip. The worker has done little new work. |
| 90 seconds | 65,536 | Consider a warm-up. Both conditions pass. |
| 90 seconds | 65,536, with events showing 7,680 cached | Skip. The worker already has the history. |

This estimates **likely eviction**. A popular prefix can survive heavy
traffic, and a cold prefix can disappear sooner. For budgeting, KVCue
assumes a full prefill when both checks pass. It still checks history
length, missing tokens, worker load, available time and [limits](configuration.md).
The heuristic supplies no measured hit count or worker recommendation.
`POST /v1/placement` returns `204` for a heuristic-only decision.

### Check the metrics

Run `kvcue check --cache-metrics --config kvcue.toml` in shadow or smart mode.
The [CLI check](cli.md#check) verifies that KVCue can read a usable sample
from each worker. A worker can pass its health check and still report an
unexpected `model_name`, for example a local model path. Set
`--served-model-name` on vLLM to the same value as KVCue's `model`.

For a local staging worker, inspect these lines privately.

```sh
curl -fsS http://127.0.0.1:8000/metrics | \
  grep -E '^vllm:(cache_config_info|request_prefill_kv_computed_tokens_sum|num_requests_running|num_requests_waiting)[{ ]'
```

- `vllm:cache_config_info` must show prefix caching enabled and a matching
  block size. KVCue reads `kv_cache_size_tokens` or calculates
  `num_gpu_blocks × block_size` when that token count is absent.
- `vllm:request_prefill_kv_computed_tokens_sum` counts newly computed prompt
  tokens. Reused tokens do not count toward turnover.
- The two readings must describe the same single engine. Missing data, a
  detected counter reset or a capacity change prevents that estimate.
  The running and waiting gauges must both show zero before a warm-up.

Check [tenant counters](monitoring.md#tenant-counters) for `heuristic_checks`,
`heuristic_unavailable` and `heuristic_evictions`. If the evidence is too
weak, expect `unknown_residency`. You can [tune the thresholds or disable
the fallback](configuration.md#automatic-cache-estimates).

## Enable KV events

For a first run, follow [quickstart option B](quickstart.md#option-b-kv-events).
It creates a temporary socket directory without administrator access.
The instructions here use a stable path for an existing deployment.

KV events are optional notifications that vLLM has stored, removed or
cleared cache blocks. KVCue matches consecutive blocks from the beginning
of the registered prompt, under the tenant's cache salt. Matching stops
at the first gap. Only the event path can compare cached lengths across
[several workers](multi-worker.md#let-kvcue-choose).

### 1. Start the publisher on vLLM

Use an isolated staging worker on the **same host** as KVCue. Install
[KVCue with the server extra](installation.md) in a separate Python environment.
The example targets the [vLLM 0.36.0 event format](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/distributed/kv_events.py).

!!! warning "Keep the socket private"
    Event frames contain prompt token IDs and tenant cache salts. Never expose
    this stream on a public port or log the frames. Use a directory that only
    the service account running vLLM and KVCue can access.

On a Linux staging host, have the administrator provision `/run/kvcue` with
mode `0700` for the service user. For a local test you can instead create
a private directory with `mktemp -d` and substitute its absolute path
everywhere below. In the vLLM environment, start or restart the worker with
[`--kv-events-config`](https://docs.vllm.ai/en/stable/cli/serve/).

```sh
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000 \
  --max-model-len 12288 --enable-prefix-caching --block-size 16 \
  --enable-prompt-tokens-details \
  --kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"ipc:///run/kvcue/worker-a.sock","topic":"kv"}'
```

ZeroMQ is the messaging library that carries events directly from vLLM to
KVCue. You do not need a separate messaging server. The endpoint identifies
the private socket. The topic selects messages on that socket. Set it
explicitly on both sides.
[vLLM 0.36 defaults to an empty topic](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/kv_events.py#L43).
KVCue defaults to `"kv"`. If vLLM already uses an empty topic, set
`kv_events_topic = ""` in KVCue.

Use an independent worker with data-parallel rank 0, one full-attention group,
standard text prompts and incremental event reporting. Match the tokenizer,
template, block size and model across workers. The index covers local GPU
blocks. It cannot measure LMCache or host storage, LoRA, multimodal prefixes
or sliding-window caches.

### 2. Connect KVCue

Save this example as `kvcue-events.toml`. If you prefer your existing
`kvcue.toml`, copy just the two `kv_events_` keys into its worker table
and use `--config kvcue.toml` in both commands below. Give each worker
its own socket and direct URL.

```toml
[settings]
mode = "shadow"
block_size = 16

[tenants]
demo = "KVCUE_APP_TOKEN"

[workers.worker_a]
base_url = "http://127.0.0.1:8000"
model = "Qwen/Qwen3-0.6B"
kv_events_endpoint = "ipc:///run/kvcue/worker-a.sock"
kv_events_topic = "kv"

[observability]
decision_log = "text"
```

In the KVCue environment, use the same application credential as your
gateway. For a fresh staging test, generate a temporary token as shown.
Start KVCue before sending traffic so it can observe new blocks.

```sh
export KVCUE_APP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
kvcue check --config kvcue-events.toml
kvcue serve --config kvcue-events.toml &
KVCUE_PID=$!
```

Keep this shell open for the check below. Stop the test service with
`kill "$KVCUE_PID"` when finished.

For an embedded application, use the [Python SDK](sdk.md#optional-vllm-events)
instead of launching the HTTP service.

### 3. Verify that events arrive

`kvcue check` and `/readyz` verify worker reachability. With the local
worker above, run the [optional KV event check](verification.md#verify-kv-events)
in the service shell. Expect `PASS worker_a 4096 cached tokens` for
this configuration. The generated template uses the name `default`.

To check your application instead, use the [authenticated API](api.md).

1. Register the exact prompt token IDs with `POST /v1/prefixes`. Keep the
   returned `handle` and `cache_salt` on the server. Pass the same salt to
   vLLM on ordinary inference from the first request.
2. After that inference finishes, send the hint at the top of this page
   without `cached_tokens`. Use at least 4,096 history tokens. `queued` means
   the check was scheduled.
3. Check `GET /v1/metrics`. An increase in `residency_estimates` confirms
   that a hint found a usable event estimate. An increase in
   `heuristic_evictions` alone indicates that the fallback ran.
4. While the user types, optionally call [`POST /v1/placement`](api.md#read-a-worker-recommendation).
   A result such as `{"worker":"worker_a","cached_tokens":7680}` is a snapshot.
   Send the actual message immediately with the same prefix and salt.
   [Verify reuse](verification.md) on the follow-up.

For an independent **SDK test** from a [checkout](installation.md#install-from-a-checkout),
run the following against the same staging worker. It sends two real follow-ups
and runs its own controller in shadow mode.

```sh
python examples/chat_vllm.py --mode shadow \
  --kv-events-endpoint ipc:///run/kvcue/worker-a.sock
```

An empty listener can produce `unknown_residency` on the first hint.
After the first real inference, compare `placement_at_send` on the second
hint with `cached_tokens` from the response. Expect `resident_or_short`
if the previous prefix is still cached and the worker is idle.

## If events stop

A listener cannot scan existing GPU memory. KVCue discards old evidence
on a disconnect, sequence gap, malformed batch, index overflow or 60 seconds
without fresh GPU evidence. A quiet worker can also time out. The listener
reconnects automatically and learns from new events. A late subscriber can
miss earlier blocks or duplicate copies.

- **One worker or a pinned target** can use the default heuristic until a
  reliable event estimate returns. To require direct estimates, set
  `heuristic_enabled = false` and leave the age-only override unset.
- **An unpinned pool** can still use workers with trustworthy events.
  If none qualifies, KVCue skips preparation. It never picks a worker
  based on aggregate pressure alone.
- **Normal messages** always follow the application's usual inference path.

The event timeout and minimum heuristic age are independent settings.
Neither is a vLLM eviction timer. To turn off event subscriptions, remove
both `kv_events_` keys from each worker and restart KVCue. Remove any
`[residency]` limits too. To stop publishing events, restart vLLM without
`--kv-events-config`.

The [GPU streaming tests](benchmarking.md#a100-streaming-tests) used
KV events on a fixed worker. They did not measure the latency impact
of the fallback heuristic or automatic worker selection. Validate those
features against your own traffic.
