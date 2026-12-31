# Logs and metrics

Use the decision log to explain a single hint, the [HTTP API](api.md) to
inspect a tenant and Prometheus to track a controller across all tenants.

## Decision logs

Edit the existing `[observability]` table in `kvcue.toml` and restart the
service. `kvcue init` enables text logs. Without this table, both decision
logging and the Prometheus endpoint stay disabled.

```toml
[observability]
decision_log = "text"  # "json" for collectors, "off" to disable
# metrics_token_env = "KVCUE_METRICS_TOKEN"
```

The service writes one final decision per valid hint to stdout. These three
shadow-mode examples generate no completion requests.

```text
INFO mode=shadow event=typing tokens=7680 decision=would_warm
INFO mode=shadow event=resume tokens=1024 decision=short_history
INFO mode=shadow event=typing tokens=8192 decision=busy
```

`tokens` counts complete history blocks in tokens. An unavailable count
appears as `-` in text or `null` in JSON. Unconfigured events appear as
`other`. The records omit token IDs, handles, salts and tenant identifiers.

## Interpret a decision

`queued` means the controller scheduled a worker check. Read the final
decision before counting a warm-up. Only the subsequent inference request’s
cache statistics can confirm reuse.

| Decision | Meaning or next check |
| --- | --- |
| `would_warm` | Shadow mode passed the checks and stopped before generation. |
| `completed` | A smart or active warm-up finished. Check the follow-up’s cached tokens. |
| `off`, `ignored_event` | Check the mode and enabled events. |
| `unknown` | Verify the handle, tenant, expiry and controller affinity. |
| `unknown_residency` | A recent history, little new worker activity, missing metrics or unavailable events can leave too little evidence. [Check cache detection](automatic-residency.md). |
| `short_history`, `resident_or_short` | Check the history length, missing tokens and missing fraction. |
| `too_late`, `too_late_after_check` | The time budget was insufficient before or after the load check. |
| `busy` | vLLM reported active or queued requests, or the connector could not verify idle status. |
| `duplicate`, `capacity`, `rate_limited` | Check cooldown, concurrent attempts and the per-tenant rate limit. |
| `cancelled` | A pending attempt stopped, for example on cancellation or handle expiry. |
| `timeout`, `backend_error` | Inspect worker availability, response format and deadlines. |

Review the [admission settings](configuration.md) before tuning limits.

## Tenant counters

With the service running locally and the application token in your shell,
request JSON counters for that token’s tenant.

```sh
printf 'Authorization: Bearer %s\n' "$KVCUE_APP_TOKEN" |
  curl -fsS -H @- http://127.0.0.1:8787/v1/metrics
```

Missing counters mean zero. With the default heuristic, compare these
counters before and after sending a hint for an older history.

| Counter | Meaning |
| --- | --- |
| `heuristic_checks` | Hints that reached the turnover check on a known, idle worker. |
| `heuristic_unavailable` | Checks missing comparable worker metrics. Check the [required metrics](automatic-residency.md#check-the-metrics) and watch for resets. |
| `heuristic_evictions` | Checks where both thresholds passed. Timing and other admission limits can still prevent a warm-up. |

If `heuristic_checks` grows while the other two stay flat, the worker
has not computed enough new prompt tokens. This is normal on a quiet worker.

With KV events enabled, `residency_estimates` counts hints for which
KVCue found at least one usable worker estimate. An estimate of zero
cached tokens counts, as does a fully cached
prefix. Multiple workers still count once per hint. Hints with an explicit
`cached_tokens` value bypass event lookup.

To check the stream, send a hint for an eligible history without
`cached_tokens` and compare counters after the decision. If `queued` and
`unknown_residency` increase while `residency_estimates` stays flat,
check the socket path, topic and [index limits](configuration.md#automatic-cache-estimates).

## Prometheus

Uncomment `metrics_token_env` in the configuration above. Supply a separate
random bearer token of at least 32 characters to the service and scraper.
For local testing, generate it before starting KVCue.

```sh
export KVCUE_METRICS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

After restarting the service with that token, check the scrape from the same
shell. Application credentials cannot access this endpoint.

```sh
printf 'Authorization: Bearer %s\n' "$KVCUE_METRICS_TOKEN" |
  curl -fsS -H @- http://127.0.0.1:8787/metrics
```

In [Prometheus](https://prometheus.io/docs/prometheus/latest/configuration/configuration/),
mount the token in the scraper and replace the example target with your
private TLS endpoint. For [Kubernetes](deployment.md#kubernetes), extend the
example ingress policy to allow the scraper to reach the controller.

```yaml
scrape_configs:
  - job_name: kvcue
    scheme: https
    authorization:
      credentials_file: /run/secrets/kvcue-metrics
    static_configs:
      - targets: ["kvcue.internal.example:443"]
```

Each series carries the controller’s `mode`. Counters reset on restart.

| Metric | What it measures |
| --- | --- |
| `kvcue_hints_total` | Valid hints received |
| `kvcue_residency_estimates_total` | Hints with at least one usable event estimate |
| `kvcue_heuristic_checks_total` | Hints that reached the turnover check |
| `kvcue_heuristic_unavailable_total` | Checks without comparable metrics |
| `kvcue_heuristic_evictions_total` | Checks indicating likely eviction |
| `kvcue_decisions_total` | Final outcomes by `decision` |
| `kvcue_prepared_tokens_total` | History tokens in completed warm-ups |
| `kvcue_warm_seconds_total` | Time spent on completed warm-ups |
| `kvcue_handles` | Currently registered histories |
| `kvcue_inflight` | Current worker checks and warm-ups |

## Grafana

With Prometheus as the data source, use this PromQL query to chart final
decisions per second by mode and outcome.

```promql
sum by (mode, decision) (rate(kvcue_decisions_total[5m]))
```

Compare this chart with first-token latency and cache hits measured by your
gateway or inference engine. A rise in `completed` alone does not establish
that users received faster responses.
