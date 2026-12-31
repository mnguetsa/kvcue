# Automatic cache detection

Your app backend registers a prompt once per turn. When typing starts,
it sends KVCue only this [hint](api.md#send-a-typing-hint).

```json
{"handle": "<handle returned by KVCue>", "event": "typing"}
```

KVCue uses **vLLM KV events** to estimate how many consecutive tokens
each worker can reuse. It checks worker load over HTTP and can prepare
one idle worker. The browser never sees the handle, tokens or cache salt.
Dynamo and LMCache are optional.

## 1. Enable events on vLLM

Use an isolated staging worker on the **same host** as KVCue. Install
[KVCue with the server extra](installation.md) in a separate Python environment.
This example targets the [vLLM 0.36.0 event format](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/distributed/kv_events.py).

!!! warning "Keep the socket private"
    Event frames contain prompt token IDs and tenant cache salts. Use a private
    directory owned by the service account, accessible only to the worker and
    KVCue. Never expose the stream over a public port or log the frames.

Have the host administrator create `/run/kvcue` with mode `0700`, owned by
the account running both processes. You can substitute another private
absolute path everywhere below. In the vLLM environment, run the following.

```sh
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000 \
  --max-model-len 12288 --enable-prefix-caching --block-size 16 \
  --enable-prompt-tokens-details \
  --kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"ipc:///run/kvcue/worker-a.sock","topic":"kv"}'
```

Set the topic explicitly. vLLM defaults to an empty topic and KVCue
defaults to `kv`. Use an independent worker with data-parallel rank 0,
one full-attention group, standard text prompts and incremental event
reporting. Match the tokenizer, template, block size and model across workers.
This integration covers local GPU blocks. It cannot measure LMCache or
host storage, LoRA, multimodal prefixes or sliding-window caches.

## 2. Try a conversation in shadow mode

From a [checkout](installation.md#install-from-a-checkout) on the same host,
run the SDK example in the KVCue environment. It sends two real follow-ups
to the staging worker. Shadow mode adds no generation requests.

```sh
python examples/chat_vllm.py --mode shadow \
  --kv-events-endpoint ipc:///run/kvcue/worker-a.sock
```

- On the first hint, an empty listener can produce `unknown_residency`.
  The first normal inference creates cache events.
- On the next hint, look for `placement_at_send` with a worker and an
  estimate. If the previous prompt remains cached and the worker is idle,
  expect `resident_or_short` and no warm-up.
- Compare that estimate with the top-level `cached_tokens` from the **real
  response**. The two can differ if the prompt changes, the worker evicts
  blocks or the hint check is still running at Send.

The demo creates its own controller. To integrate the SDK, keep a
[long-lived controller](sdk.md#automatic-cache-estimates) across conversations.
For an HTTP service, continue below.

## 3. Connect the HTTP service

Save this as `kvcue-events.toml`. Start KVCue before sending traffic so it
can observe new blocks from the beginning.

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

Generate a temporary token for staging and give your backend the same
credential through a private channel.

```sh
export KVCUE_APP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
kvcue check --config kvcue-events.toml
kvcue serve --config kvcue-events.toml
```

`check` verifies configuration and worker health. Verify **event delivery**
using [tenant counters](monitoring.md#tenant-counters) after a real turn.
Look for `residency_estimates` increasing on eligible hints. Follow the
[rollout checklist](deployment.md#rollout-and-rollback) before switching to `smart`.

## 4. Connect your app backend

Use the [authenticated HTTP API](api.md) from the backend.

1. **Register the history.** Send the exact prompt token IDs to
   `POST /v1/prefixes`. Store the returned `handle` and `cache_salt` with
   the authenticated conversation. To track the first turn, obtain the
   salt before that inference and include it on the vLLM request.
   Keep the same salt across turns. Replace the handle when the prompt changes.
2. **Signal typing.** After a reply, the next time typing starts, send the
   two fields above to `POST /v1/hints`. `queued` means the check is running.
   Omit `cached_tokens`. The default lead time is one second.
3. **Optionally read the choice.** While the user types, send only the
   handle to `POST /v1/placement`. A response such as
   `{"worker":"worker_a","cached_tokens":7680}` is a snapshot. A `204` means
   there is no usable choice. A recommendation can precede warm-up completion.
4. **Send immediately.** Your router makes the final decision. Prefer
   the suggested worker if it still has capacity. Use normal routing
   if no suggestion is ready. Reuse requires the same prefix and salt.
   [Verify actual hits](verification.md) on the follow-up.

## How KVCue decides

KVCue indexes [block stores and removals](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/block_pool.py)
separately for each worker. The index matches full blocks from the start
of the registered prompt, under the tenant's salt. It counts only the
unbroken prefix. Cached blocks beyond a gap cannot extend the match.

For [multiple workers](multi-worker.md), omit `worker` at registration.
KVCue checks the longest known prefix first, skips busy or reserved workers
and rechecks the chosen estimate after reading `/metrics`. Pinning a worker
limits the search to that worker.

For an 8,192-token history, suppose A holds 6,144 tokens and B holds 2,048.

| Situation | Default smart decision |
| --- | --- |
| A is idle | Recommend A. Only 2,048 tokens are missing, so skip preparation. |
| A is busy and B is idle | Consider preparing B. Its 6,144 missing tokens clear both thresholds. Time and capacity checks still apply. |
| Both are busy | Skip preparation. |
| Neither estimate is trustworthy | Skip with `unknown_residency`. |

## When an estimate is unavailable

Events are best effort. A new listener cannot scan existing GPU memory.
Until it observes enough evidence, an unseen prefix has **unknown** residency.
KVCue can identify a miss from a complete stream, a cache-clear event or
a tracked eviction. A late subscriber can still recognize a fully observed
prefix. If it missed an earlier duplicate copy, a later removal can
underestimate what remains. KVCue discards old evidence after disconnects, sequence gaps,
invalid batches, index overflow or 60 seconds without fresh GPU evidence.
A quiet worker can also time out.

Tune [per-worker limits](configuration.md#automatic-cache-estimates) for your
deployment. Without events you can still supply an explicit estimate for
a pinned worker. Use zero only for a known miss.

The event integration was tested locally with synthetic events, including
the vLLM 0.36.0 publisher and two-worker HTTP tests with simulated inference.
The [earlier A100 results](benchmarking.md#controlled-a100-tests) used pinned
workers. Measure the effect of automatic selection separately on your workload.
