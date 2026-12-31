# HTTP API

Use the HTTP service when KVCue runs in a separate process. Your trusted
application backend registers history and sends hints. The
[frontend example](recipes.md#frontend-integration) shows how the browser
signals activity without sending a draft or receiving KVCue credentials.

## Authentication

Each `/v1/` request requires one `Authorization: Bearer <application-token>`
header. The service derives the tenant from the credential. Give each
tenant a distinct random token of at least 32 ASCII characters and reference
its environment variable in `[tenants]`. Use separate credentials for vLLM
and Prometheus.

Send POST bodies as UTF-8 JSON objects with `Content-Type: application/json`.
The maximum body size is 1 MiB. The service rejects unknown fields,
duplicate JSON keys and query strings on authenticated routes.

## Send a typing hint

Register each new history with `POST /v1/prefixes`. When typing starts,
send the returned `handle` and the event to `POST /v1/hints`. This works
with a standard vLLM worker without configuring a KV event socket.

```json
{"handle": "<returned-handle>", "event": "typing"}
```

KVCue uses [available cache evidence](automatic-residency.md) to decide
whether to prepare the history. `{"decision":"queued"}` schedules a check.
See the [final decision](monitoring.md) to learn whether KVCue prepared
the cache or skipped the hint.

## Try a shadow hint

Start the [service](quickstart.md) in shadow mode. Run this example in a
shell with the same `KVCUE_APP_TOKEN` as the service. It registers 7,680
synthetic tokens on the default worker and simulates a known cache miss
without an event stream.

```sh
python - <<'PY'
import os
import httpx

auth = {"Authorization": "Bearer " + os.environ["KVCUE_APP_TOKEN"]}
with httpx.Client(base_url="http://127.0.0.1:8787", headers=auth, trust_env=False) as api:
    response = api.post("/v1/prefixes", json={"token_ids": list(range(7680))})
    prefix = response.raise_for_status().json()
    hint = {"handle": prefix["handle"], "event": "typing", "cached_tokens": 0}
    print(api.post("/v1/hints", json=hint).raise_for_status().json())
    print(api.get("/v1/metrics").raise_for_status().json())
PY
```

A response of `{"decision":"queued"}` schedules a worker check. The first
metrics read may still show `inflight: 1`. Read `GET /v1/metrics` again or
look in the [decision logs](monitoring.md) for `would_warm` or `busy`.
Shadow mode never requests a generation.

## Register and manage history

| Endpoint | JSON body | Success |
| --- | --- | --- |
| `POST /v1/prefixes` | `token_ids` array and optional `worker` name | `201` with `handle` and `cache_salt` |
| `POST /v1/hints` | `handle` and optional hint fields below | `200` with `decision` |
| `POST /v1/placement` | `{"handle":"…"}` | `200` with `worker` and `cached_tokens`, or `204` if unavailable |
| `POST /v1/cancel` | `{"handle":"…"}` | `204` with no body |
| `POST /v1/forget` | `{"handle":"…"}` | `204` with no body |

Register the exact prompt token IDs. To use KVCue's salt from the first
inference, [register the prompt before that request](recipes.md#connect-the-gateway)
and start hinting after the turn completes. Each ID must be an
integer from 0 to 2,147,483,647 and valid for the target model. KVCue accepts
one full block through `max_prefix_tokens` (16 to 32,768 tokens by default)
and discards a trailing incomplete block.

With one worker, you can omit `worker`. With several, specify `worker`
to pin the handle or omit it for event-based selection. Without event
sources, omitting `worker` in a pool requires a worker named `default`.
To reuse the cache, route the follow-up to the prepared worker with
the same token prefix and returned tenant salt.

`cancel` attempts to stop work and retains the handle and cooldown. The
engine may already have scheduled the request. `forget` also removes the
registration. Both operations return `204` for a well-formed unknown handle.
The inference engine controls eviction of its cached blocks.

## Hint fields and decisions

| Field | Accepted value | Default |
| --- | --- | --- |
| `handle` | Opaque string returned by registration | Required |
| `event` | 1–64 ASCII letters, digits, underscores or hyphens | `typing` |
| `cached_tokens` | Optional nonnegative integer for a pinned or single worker. Use `0` only for a known miss. | Omit for automatic detection |
| `lead_ms` | Estimated milliseconds until submission, an integer from 1 to 60,000 | `1000` |

An explicit `cached_tokens` overrides detection. JSON `null` is invalid.
If you omit the field, KVCue prefers a reliable KV event estimate.
For a known target, smart and shadow modes can fall back to history age
and cache pressure from vLLM's `/metrics`. If evidence is insufficient,
expect `unknown_residency` either immediately or after `queued`. The
heuristic cannot choose among several unpinned workers.

An expired or inaccessible handle yields `unknown`. Policy decisions such
as `short_history`, `duplicate`, `capacity` and `rate_limited` return `200`.

## Read a worker recommendation

Optionally call `POST /v1/placement` with the handle while the user is
typing. A `200` response gives the worker selected using KV events and its
current estimated prefix length in tokens.

```json
{"worker": "worker_a", "cached_tokens": 7680}
```

The lookup returns `204` with no body when there is no selection or
the estimate is unknown. A heuristic decision alone provides no placement
or cached-token count. The lookup never waits for a check or forwards inference.
Your router still chooses the destination. Use your normal route immediately
if no recommendation is available when the user sends.

If a live warm-up completes, check the actual follow-up's cached-token count
to verify reuse. Always send the user's message independently of the hint.

## Health and metrics

| Endpoint | Access | Response |
| --- | --- | --- |
| `GET /healthz` | No token | `200` with `ok` |
| `GET /readyz` | No token | `200` if ready, `503` if unavailable. Off mode skips backend checks. |
| `GET /v1/metrics` | Application token | `200` with tenant counters and current handle and in-flight counts |
| `GET /metrics` | Separate read-only token | `200` with controller-wide Prometheus metrics when enabled, `404` when disabled |

## Errors and recovery

| HTTP status | Next step |
| --- | --- |
| `400` | Check fields, types, token counts, worker name and unexpected query parameters. Omit `cached_tokens` for an unpinned multi-worker handle. |
| `401` | Check the bearer credential and its role. |
| `413` | Reduce the request body to at most 1 MiB. |
| `415` | Set the JSON content type. |
| `500` | Skip preparation and inspect service health. |
| `503` | Check readiness and capacity. Registration may have reached a configured limit. |

Keep traffic private and use TLS outside loopback. Keep tokens, handles
and salts out of logs. Handles, salts and counters live in one controller's
memory. Route follow-ups to the same controller and register histories again
after a restart. See [production deployment](deployment.md) for rollout
and [vLLM security guidance](https://docs.vllm.ai/en/stable/usage/security/)
for multi-tenant considerations.
