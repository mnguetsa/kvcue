# Architecture

KVCue prepares the **shared prefix of two consecutive turns** on one
vLLM worker. That prefix is the part of the token sequence that stays
identical when the user adds a new message. Preparing it early can
reduce the wait after Send, even if the worker has evicted the old KV blocks.

Deploy KVCue alongside the application gateway, either as a Python library
or a private HTTP service. The gateway owns authentication, tokenization,
session state and worker placement. **KVCue never proxies normal inference.**

![KVCue can warm worker A for this chat. The router sends the follow-up to A and other conversations to worker B.](assets/architecture.svg)

Here, the router sends the follow-up to worker A. KVCue can recommend
A using [vLLM cache events](automatic-residency.md), or your gateway can
[choose a worker](multi-worker.md) when it registers the prompt.

## A conversation turn

1. **Register the history.** Your app backend saves the handle and salt
   for the authenticated conversation. Send the same salt on ordinary
   inference [from the first turn](recipes.md#connect-the-gateway).
   Replace the handle when history changes.
2. **When typing starts**, the gateway checks conversation ownership and
   sends the handle and event. KVCue evaluates the target worker. With
   KV events, it can [recommend an idle worker](api.md#read-a-worker-recommendation)
   with the longest matching prefix while the user types.
3. **On Send**, submit immediately through the usual router. Prefer the
   prepared worker only if it still has capacity. Use the same token prefix
   and salt. If the route changes or the hint service is unavailable, skip
   preparation and preserve the application’s normal isolation policy.

See the [browser and gateway examples](recipes.md#frontend-integration)
for the event payloads and server-side state.

## How a worker gets warm

A trusted cached-token count from the gateway takes priority. Otherwise,
KVCue uses KV events when available to track the blocks vLLM stores or removes.

On a known worker without a reliable event estimate, smart and shadow
modes use a [fallback heuristic](automatic-residency.md). By default,
the 60-second minimum age starts at registration and resets on evidence
of reuse or a successful warm-up. The worker must also have computed enough
new prompt tokens since a background measurement to fill its GPU cache
once. This makes eviction plausible. The exact prefix length remains
unknown. If evidence is insufficient, KVCue skips preparation.

Smart mode checks the history length, the missing portion, the time
before submission and limits on speculative work. It checks worker load
through `/metrics`. If all checks pass, KVCue sends the registered token IDs and
cache salt to `/v1/completions`. The [vLLM connector](sdk.md#vllm-connector)
appends a dummy token so the final full history block can be reused.
vLLM processes the missing prefix and can keep the resulting KV blocks
for the next turn. KVCue discards the single generated token.

By default, smart mode needs at least 4,096 missing tokens and at least
half the prefix missing. For an 8,192-token prefix with 6,144 tokens
still resident, only 2,048 tokens need work, so KVCue skips preparation.
[Shadow mode](configuration.md#admission-modes) evaluates eligible hints
without sending a completion.

## Router and storage options

| Existing infrastructure | Integration point |
| --- | --- |
| Direct vLLM | Enable [prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/). Expose `/health`, `/metrics` and `/v1/completions` privately to KVCue. |
| [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/router-design) (optional) | Keep Dynamo on the normal inference path. Configure a direct endpoint for each vLLM worker. Your gateway can use KVCue's worker recommendation if the router supports it. |
| [LMCache](https://docs.lmcache.ai/kv_cache/cpu_ram.html) (optional) | Configure the KV connector on the vLLM worker. vLLM handles restores through that connector. KVCue tracks local GPU blocks and never queries LMCache directly. |

If you use a shared frontend, verify worker placement and cache-salt
propagation. A follow-up routed elsewhere can miss the warmed prefix.

## State and failure boundaries

A handle refers to a token sequence in one controller process. Route
registration, hint and cancellation calls to that process. A restart
or expiration requires a fresh registration. Keep credentials, token
IDs and salts inside the trusted backend. Even without message text,
token IDs can reveal conversation content.

A completed warm-up tells you that the request succeeded. The prefix
can still be evicted before the user presses Send. [Verify reuse](verification.md)
on the target worker and [measure TTFT](benchmarking.md) at the gateway
before enabling speculation for real traffic.
