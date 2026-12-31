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

## Try a shadow hint

Start the [service](quickstart.md) in shadow mode. Run this example in a
shell with the same `KVCUE_APP_TOKEN` as the service. It registers 7,680
synthetic tokens on the default worker and simulates a known cache miss.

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
| `POST /v1/cancel` | `{"handle":"…"}` | `204` with no body |
| `POST /v1/forget` | `{"handle":"…"}` | `204` with no body |

Register the exact prompt token IDs. To use KVCue's salt from the first
inference, [register the prompt before that request](recipes.md#connect-the-gateway)
and start hinting after the turn completes. Each ID must be an
integer from 0 to 2,147,483,647 and valid for the target model. KVCue accepts
one full block through `max_prefix_tokens` (16 to 32,768 tokens by default)
and discards a trailing incomplete block. Omitting `worker` selects the worker
named `default`. Use the same worker, matching
prefix and returned tenant salt on the real follow-up.

`cancel` attempts to stop work and retains the handle and cooldown. The
engine may already have scheduled the request. `forget` also removes the
registration. Both operations return `204` for a well-formed unknown handle.
The inference engine controls eviction of its cached blocks.

## Hint fields and decisions

| Field | Accepted value | Default |
| --- | --- | --- |
| `handle` | Opaque string returned by registration | Required |
| `event` | 1–64 ASCII letters, digits, underscores or hyphens | `typing` |
| `cached_tokens` | Nonnegative integer estimate for this worker. Use `0` for a known miss. | Omit if unknown |
| `lead_ms` | Estimated milliseconds until submission, an integer from 1 to 60,000 | `1000` |

Omit unknown estimates. JSON `null` is invalid. With the default
[settings](configuration.md), an otherwise eligible history with unknown
residency yields `unknown_residency`. An expired or inaccessible handle
yields `unknown`. Policy decisions such as `short_history`, `duplicate`,
`capacity` and `rate_limited` are normal `200` responses.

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
| `400` | Check fields, types, token counts, worker name and unexpected query parameters. |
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
