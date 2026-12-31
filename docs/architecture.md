# Architecture

KVCue prepares the **shared prefix of two consecutive turns** on one
vLLM worker. That prefix is the part of the token sequence that stays
identical when the user adds a new message. Preparing it early can
reduce the wait after Send, even if the worker has evicted the old KV blocks.

Deploy KVCue alongside the application gateway, either as a Python library
or a private HTTP service. The gateway owns authentication, tokenization,
session state and worker placement. **KVCue never proxies normal inference.**

![KVCue can warm worker A for this chat. The router sends the follow-up to A and other conversations to worker B.](assets/architecture.svg)

In this example, the gateway selects worker A. The [multi-worker deployment
guide](multi-worker.md) shows how to configure both workers and keep the
follow-up on the prepared worker.

## A conversation turn

1. **After a turn**, the gateway registers the completed history and worker
   name. Store the returned handle, cache salt and worker against the
   authenticated conversation. Replace the handle when history changes.
2. **When typing starts**, the gateway checks conversation ownership and
   sends the handle, estimated cache residency and expected lead time.
   KVCue checks the selected worker and may request one output token.
   A missing long prefix can still require an expensive prefill.
3. **On Send**, submit immediately through the usual router. Prefer the
   prepared worker only if it still has capacity. Use the same token prefix
   and salt. If the route changes or the hint service is unavailable, skip
   preparation and preserve the application’s normal isolation policy.

See the [browser and gateway examples](recipes.md#frontend-integration)
for the event payloads and server-side state.

## How a worker gets warm

The gateway estimates the cached token count for the selected worker.
In smart mode KVCue checks the length of the history and its missing
portion, the time available before submission, and local limits on
speculative work. Only an eligible hint triggers a worker load check.
If the worker appears idle, KVCue sends the registered token IDs and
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
| [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/router-design) (optional) | Keep Dynamo on the normal inference path. Configure a direct `[workers.<name>]` endpoint for each vLLM worker and register the target by name. KVCue does not ask Dynamo to select or pin a worker. |
| [LMCache](https://docs.lmcache.ai/kv_cache/cpu_ram.html) (optional) | Configure the KV connector on the vLLM worker. vLLM handles restores through that connector. KVCue uses the application’s cache estimate and never queries LMCache directly. |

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
