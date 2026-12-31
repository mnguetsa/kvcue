# Troubleshooting

Follow one synthetic conversation from the gateway to the worker. Keep
normal inference running independently while you diagnose hints. Avoid
logging prompts, token IDs, credentials, salts or handles.

## The service will not start

Run these checks in the service environment with its configuration and
credentials available.

```sh
python -m kvcue --version
python -m pip check
python -m kvcue check --config kvcue.toml
```

If `python -m kvcue` works but `kvcue` does not, activate the environment
where you installed the package. Both `check` and `serve` require the
[server extra](installation.md). Check the [CLI errors](cli.md#common-errors)
for missing credentials and TOML issues.

## The service is running but requests fail

Check the local controller using the default listener.

```sh
curl -i http://127.0.0.1:8787/healthz
curl -i http://127.0.0.1:8787/readyz
```

| Symptom | Next check |
| --- | --- |
| `/healthz` succeeds but `/readyz` returns `503` | From the controller network, check each worker’s `/health`. Expect HTTP 200 with an empty body. Check TLS, credentials and direct routing. Container loopback reaches the container itself. |
| `401` | Use the application token for `/v1/` routes and the separate scraper token for KVCue’s `/metrics`. Reserve the worker key for vLLM. |
| KVCue’s `/metrics` returns `404` | Enable `metrics_token_env` and restart. Tenant JSON counters remain available at `/v1/metrics`. |
| Registration returns `503` | Check [capacity limits](configuration.md#capacity-and-lifetime). Forget obsolete registrations or allow them to expire. |

For malformed requests, compare the body and headers with the
[HTTP example](api.md#try-a-shadow-hint).

## The worker is ready but KV events are missing { #kv-event-delivery }

`Ready in shadow mode` confirms the worker answered over HTTP. The
[socket check](verification.md#verify-kv-events) also requires a fresh
cache update. Use an idle staging worker and check the following.

| What you see | What to check |
| --- | --- |
| No socket file | Start vLLM with `--kv-events-config`. Verify the absolute path and directory permissions. If using containers, [share the private directory](multi-worker.md#separate-machines-or-containers). |
| `queued` followed by `unknown_residency` | Match the endpoint and topic exactly. Set `kv` on both sides. Restart KVCue after editing the TOML file, then rerun the full check with a fresh history. |
| `busy` or no placement | Check the worker’s running and waiting requests. KVCue can read events and still decline a busy worker. |
| Zero or partial match | Use the returned `cache_salt` and the exact token IDs from the first inference. Check block size, eviction and [index limits](configuration.md#automatic-cache-estimates). |
| `resident_or_short` and a full match | The socket worked. The worker already has the history, so KVCue skipped the warm-up. |

For ongoing traffic, check [tenant counters](monitoring.md#tenant-counters).
`residency_estimates` counts usable event estimates, including zero.
`heuristic_evictions` counts likely misses inferred from HTTP metrics.
An explicit `cached_tokens` value bypasses both checks.

## A hint produces no warm-up

Check the [final decision](monitoring.md#interpret-a-decision) after
`queued`. A shadow controller stops at `would_warm`. If no decisions
appear, check `decision_log` or read [tenant counters](monitoring.md#tenant-counters).

- **`unknown`** — Check tenant and controller affinity. After a restart or
  expiry, register the history again and refresh the stored handle and salt.
- **`unknown_residency`** — Check that the [fallback heuristic](automatic-residency.md)
  has a known worker. Inspect vLLM's `/metrics` for `vllm:cache_config_info`
  and `vllm:request_prefill_kv_computed_tokens_sum` for the same engine.
  A recent registration, a quiet worker or a counter reset can leave too
  little evidence. If you use KV events, check socket
  permissions, topic, block size, salt, freshness and
  [tenant counters](monitoring.md#tenant-counters). Health checks alone
  cannot verify the stream. Use `cached_tokens=0` only for a known miss.
- **`resident_or_short`** — Check both the number and fraction of missing
  tokens. A long history can still be mostly cached. See the
  [threshold examples](configuration.md#history-and-cache-thresholds).
- **`busy` on an idle worker** — Inspect the worker’s own `/metrics`.
  KVCue expects zero-valued `vllm:num_requests_running` and
  `vllm:num_requests_waiting` series with matching labels. Missing,
  unreadable or ambiguous gauges also cause KVCue to skip work.
- **`too_late_after_check`** — The load check consumed part of the
  available time. Measure worker response time and how early the
  [gateway sends hints](recipes.md). Keep the user’s request independent.

## A completed warm-up produces no hit

1. Run the [staging probe](verification.md) against one idle worker.
   If usage details are missing, enable `--enable-prompt-tokens-details`.
   For a partial hit, check prefix caching and 16-token blocks.
2. Compare the follow-up’s destination, model, tenant salt and full-block
   token prefix with the warm-up. Check chat templates and added special
   tokens. A load balancer can send the follow-up to a different replica.
3. Check timing. The request may arrive before preparation finishes, or
   the engine may evict blocks before the follow-up arrives.

If a different tenant gets a hit in the isolation probe, stop the rollout
and verify salt handling end to end. If cache hits increase but latency
regresses, [disable hints](deployment.md#rollout-and-rollback) and compare
against the same traffic and routing policy with hints off.
