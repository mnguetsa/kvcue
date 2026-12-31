# Multi-worker deployment

One controller can recommend **one idle vLLM worker per hint** using
cache events. Without events, pin a conversation to a specific worker
or use the worker named `default`. The [default heuristic](automatic-residency.md#default-heuristic)
can estimate likely eviction on that worker. It cannot locate a chat across replicas.
The router still handles the user's message, even when preparation is skipped.

![The gateway targets vLLM worker A for preparation. The router sends this chat to A and other chats to worker B.](assets/architecture.svg)

The dashed path shows optional preparation for this chat. The solid
paths show ordinary inference. Other conversations can target B for
both preparation and inference.

## Let KVCue choose

Follow [Enable KV events](automatic-residency.md#enable-kv-events) on one host.
Start a second independent worker on port `8001` with the same model and
topic, a separate GPU and `ipc:///run/kvcue/worker-b.sock` as its
`--kv-events-config` endpoint. Add this table to `kvcue-events.toml`.

```toml
[workers.worker_b]
base_url = "http://127.0.0.1:8001"
model = "Qwen/Qwen3-0.6B"
kv_events_endpoint = "ipc:///run/kvcue/worker-b.sock"
kv_events_topic = "kv"
```

Omit `worker` when registering. Send only the handle and `typing` event.
KVCue considers workers with reliable estimates, starting with the longest
cached prefix. It skips busy workers and can check another within the same
time budget. Only one can receive a warm-up. Your router can use
[`POST /v1/placement`](api.md#read-a-worker-recommendation) before Send.

For embedded use, see the [two-worker SDK example](sdk.md#automatic-cache-estimates).
The following examples show **pinned targets** without event streams.

## Try two workers without GPUs

[Install from a checkout](installation.md#install-from-a-checkout) and run
the [Python SDK example](https://github.com/mnguetsa/kvcue/blob/main/examples/multi_worker.py)
from the repository root.

```sh
python examples/multi_worker.py
```

```text
worker=worker_a admission=queued outcome=completed
worker=worker_b admission=queued outcome=completed
worker=worker_a admission=queued outcome=busy
warmups worker_a=1 worker_b=1
```

The example uses two in-memory workers and three synthetic histories.
The last hint targets busy A while B is idle. B's warm-up count stays at
one because the handle is pinned to A. The counts
show dispatch decisions. To measure cache hits, [verify reuse](verification.md)
on the inference worker.

## Connect real workers

Use one stable endpoint per vLLM replica. Match the tokenizer, chat template,
model and cache block size for workers serving the same conversations.
Enable prefix caching on each. For two GPUs on one staging host, run one
command per terminal in the vLLM environment.

```sh
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000 \
  --enable-prefix-caching --enable-prompt-tokens-details --block-size 16
```

```sh
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8001 \
  --enable-prefix-caching --enable-prompt-tokens-details --block-size 16
```

### Python SDK

From the checkout on the same host, run the example in shadow mode to
check both workers. It reads `/metrics` on each and sends no prompts or
generation requests. Expect `would_warm` on idle workers and `busy` when
a worker is occupied or KVCue cannot verify its load.

```sh
export VLLM_A_URL=http://127.0.0.1:8000
export VLLM_B_URL=http://127.0.0.1:8001
export VLLM_MODEL=Qwen/Qwen3-0.6B
python examples/multi_worker.py --live-shadow
```

In an embedded gateway, pass the worker map to one long-lived controller.
This standalone probe shows how to select A for a known cold prefix.

```python
import asyncio
import os

from kvcue import KVCue, Settings, VLLMBackend


async def main():
    workers = {
        f"worker_{name.lower()}": VLLMBackend(
            os.environ[f"VLLM_{name}_URL"],
            os.environ["VLLM_MODEL"],
            api_key=os.getenv(f"VLLM_{name}_API_KEY"),
        )
        for name in ("A", "B")
    }
    async with KVCue(workers, settings=Settings(mode="shadow"), on_decision=print) as cue:
        handle = cue.register("demo", [42] * 7680, worker="worker_a")
        print(cue.hint("demo", handle, event="typing", cached_tokens=0))
        await cue.drain()  # Wait only in this diagnostic.


asyncio.run(main())
```

For live inference, use `cue.cache_salt(tenant)` on the first request
and subsequent turns. Send the actual message immediately with the same
prefix and salt. The [multi-turn recipe](recipes.md#multi-turn-chat-with-vllm)
shows tokenization and follow-up cache measurements.

## Configure the HTTP service

Use the [server extra](installation.md) for a standalone controller.
Save this complete configuration as `kvcue-multi.toml`.

```toml
[settings]
mode = "shadow"
allowed_hints = ["typing", "resume"]
block_size = 16
max_inflight = 4

[tenants]
demo = "KVCUE_APP_TOKEN"

[workers.worker_a]
base_url = "http://127.0.0.1:8000"
model = "Qwen/Qwen3-0.6B"

[workers.worker_b]
base_url = "http://127.0.0.1:8001"
model = "Qwen/Qwen3-0.6B"

[observability]
decision_log = "text"
```

In a local staging shell, generate a temporary credential, check the
workers, then start the service. Wait for startup before continuing in
the same shell.

```sh
export KVCUE_APP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
kvcue check --config kvcue-multi.toml
kvcue serve --config kvcue-multi.toml &
KVCUE_PID=$!
```

### Register a history and send a hint

Choose `worker_a` or `worker_b` in `POST /v1/prefixes`. This configuration
has no worker named `default`, so omitting `worker` returns HTTP 400.
The hint carries the handle, which already identifies the target.

```sh
python - <<'PY'
import os
import httpx

headers = {"Authorization": "Bearer " + os.environ["KVCUE_APP_TOKEN"]}
with httpx.Client(base_url="http://127.0.0.1:8787", headers=headers, trust_env=False) as api:
    history = {"worker": "worker_a", "token_ids": [42] * 7680}
    prefix = api.post("/v1/prefixes", json=history).raise_for_status().json()
    hint = {"handle": prefix["handle"], "event": "typing", "cached_tokens": 0}
    print(api.post("/v1/hints", json=hint).raise_for_status().json())
PY
```

`queued` acknowledges the check. Look for `would_warm` or `busy` in
the [decision log](monitoring.md#decision-logs). Repeat with `worker_b`
after the first check finishes. Keep the returned `cache_salt`, handle
and target together in trusted gateway state. Stop the local service when done.

```sh
kill "$KVCUE_PID"
```

## Keep the follow-up on the prepared worker

1. **Register.** Pin the prompt to a worker or enable automatic selection.
   Keep calls for that handle on the same KVCue controller process.
2. **Hint.** Send the handle and event. If the event stream fails, KVCue
   can still apply the heuristic to a pinned worker. Without a pin, it
   needs usable events from at least one worker to recommend a route.
3. **Send.** Route to that worker when it has capacity. Use the same
   token prefix and tenant salt. Verify the destination and inspect
   `usage.prompt_tokens_details.cached_tokens` on the real response.
4. **Change targets.** If the router serves the user on B instead of A,
   the blocks warmed on A may be unavailable. Retire the obsolete handle
   with `forget` and register the updated prompt for the new target.
   A hint cannot reassign a pinned handle.

### NVIDIA Dynamo

Keep [Dynamo](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/router-design)
on the inference path. In the gateway, map each KVCue worker name to its
direct vLLM endpoint and the corresponding Dynamo destination. KVCue
doesn't discover Dynamo workers or pin requests through its router.

If your deployment supports [explicit routing](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/custom-routing-api-reference),
verify that the actual worker and rank match the gateway’s selection
and that the salt survives forwarding. A routing preference can change
with load. When placement is unpredictable, start in shadow mode and
measure how often hints and follow-ups would reach the same worker.

### Separate machines or containers

- KV event subscriptions require a private local IPC socket per worker.
  Containers on the same host can share the socket directory with restricted
  permissions. For separate hosts, use a local controller per host or pin
  the target and use the HTTP metrics heuristic or a trusted estimate.
- Replace loopback with distinct private HTTPS origins such as
  `https://worker-a.internal` and `https://worker-b.internal`. Each must
  reach one specific replica. A shared load-balanced URL can route
  the load check and warm-up to different workers.
- Allow the controller to access `/health`, `/metrics` and `/v1/completions`
  on each origin. For authenticated workers, add `api_key_env = "VLLM_A_API_KEY"`
  under `[workers.worker_a]` and the corresponding `VLLM_B_API_KEY` setting
  under B. Inject values through your secret manager. The SDK example
  accepts those same variables.
- A single controller can manage many workers. For multiple controller
  processes, [keep related calls together](deployment.md#kubernetes).
  Handles and salts live in process memory.

## Busy workers and capacity

| Situation | What happens |
| --- | --- |
| A reports running or queued requests while B is idle | An automatic hint can select B if its cache estimate is known. A hint pinned to A finishes as `busy`. |
| A check or warm-up is pending for the same tenant or worker | A new attempt can return `capacity`. Distinct tenants can prepare on different workers concurrently. |
| A worker is unhealthy | `kvcue check` fails and `/readyz` returns 503 in enabled modes. Continue normal inference independently of KVCue. |
| A worker consistently takes longer to warm | Smart mode learns a separate timing adjustment for each tenant and worker. |

The default controller limit is four concurrent attempts, with one per
worker and one per tenant. See [capacity settings](configuration.md#capacity-and-lifetime)
and [timing adaptation](configuration.md#timing-and-adaptation).
Before switching to `smart`, verify cache isolation on **each** worker
and follow the [rollout checklist](deployment.md#rollout-and-rollback).
