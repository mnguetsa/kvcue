# KVCue

**Selective KV Cache Prefetching for Long-Context LLM Conversations**

KVCue uses a typing or resume event to prepare a conversation’s history on an
idle vLLM worker. The application sends a handle for a previously submitted
prompt. The draft stays on the client. When the user presses Send, inference
proceeds through the application’s existing route, even if KVCue is down.

**0.2.0rc2 · Python 3.11+ · Shadow mode by default**

The best opportunity is a long history that has left GPU memory. Across six
paired A100 probes with that condition, advance preparation saved **115 ms**
on average. In a simulation of mixed traffic the average saving was **2.4 ms**.
The [measurements](#results) explain the difference.

## Contents

[Install](#install) · [Quickstart](#quickstart) · [Results](#results) ·
[Architecture](#inference-architecture) · [Python SDK](#python-sdk) · [Admission settings](#admission-settings) ·
[HTTP service](#http-service) · [Logs and metrics](#logs-and-metrics) · [Deployment](#deployment) ·
[Kubernetes](#kubernetes) · [Verification](#verification) · [Development](#development)

## Install

Python 3.11+ and Git are enough for the quickstart. Install from GitHub
in a virtual environment. The `server` extra includes the optional HTTP
service. Omit `[server]` for just the Python SDK, CLI and vLLM connector.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "kvcue[server] @ git+https://github.com/mnguetsa/kvcue.git@main"
```

From a checkout, use `python -m pip install '.[server]'`. Pin the Git
revision or a tested wheel when deploying.

## Quickstart

Run an offline check without a model, GPU or network connection.

```sh
kvcue --version
kvcue demo
kvcue demo --mode shadow
kvcue demo --mode off
kvcue init
```

The demo uses an in-memory backend. Smart mode prepares 7,680 synthetic
tokens. Shadow mode records `would_warm` and off mode skips the hint.
Neither prepares tokens. `kvcue init` creates `kvcue.toml` in the working
directory without overwriting an existing file.

**Connect a worker.** With an existing vLLM server, set `base_url` and
`model` in `kvcue.toml`. For a fresh staging worker with vLLM and a GPU
already installed, run this in a separate terminal.

```sh
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --enable-prefix-caching \
  --enable-prompt-tokens-details --block-size 16
```

**Start KVCue.** Run it in the background so you can send
[the first request](#http-service) from the same shell. Keep the token private.

```sh
export KVCUE_APP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
kvcue check
kvcue serve &
KVCUE_PID=$!
```

Expect `Ready in shadow mode` and a listener at `127.0.0.1:8787`.
Watch the service terminal for [hint decisions](#logs-and-metrics).
For live warm-ups, change `mode` to `"smart"` and restart after verifying
cache reuse on staging. Stop the background service with `kill "$KVCUE_PID"`.

## Results

The following studies motivated the admission policy. They used earlier
experiment drivers. The numbers are **not a benchmark of the release candidate**.

| Environment and condition | Without preparation | With preparation | Change in mean wait |
| --- | ---: | ---: | ---: |
| Two A100s, 7,680 tokens evicted, six paired probes | 190.81 ms | 75.35 ms | −60.5% |
| Two A100s, same history resident, two pairs | 80.14 ms | 75.92 ms | −5.3% |
| Qwen trace replay, long and fully evicted | 539.10 ms | 428.00 ms | −21.0% |
| Qwen trace replay, all long histories | 349.90 ms | 311.82 ms | −11.0% |
| Qwen trace replay, all 43,058 requests | 242.55 ms | 240.18 ms | −1.0% |

**Hardware.** Two idle A100 40 GB workers ran Qwen3-0.6B, vLLM, Dynamo and
private LMCache pools. Each pair sent identical follow-ups on a fixed deadline
and alternated the hinted worker. When both GPU and host missed, one-token
preparation took 177–187 ms. Even one second of notice was enough. The wait
includes launch delay. Two partial host restores were excluded. The small
resident sample cannot establish a dependable gain. [Paired observations](benchmarks/data/history.csv)

**Local replay.** [Alibaba Qwen Trace A](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)
provided two hours of arrivals, parent links and token counts. Of 1,419
follow-ups sharing at least 7,680 input tokens, roughly 478 per run had a
completed parent and zero baseline reuse. The CPU model simulated typing,
placement, queueing and eviction. Percentage changes average ten paired
seeds on one trace. Overall p95 time to first token fell **0.9%** and
uncached prompt work rose **1.6%**. The simpler BLIS replay of one idle,
evicted follow-up fell from 571.02 to 32.89 ms. A resident follow-up was
unchanged. [Original experiments](https://github.com/mnguetsa/kvcue/tree/a1d5f038d125d672a3607962c8acb178a7b382d0)

**When to skip.** Warming every available history raised simulated p95 by
4.1%. With only 100 ms of notice, even the selective replay spent 11.3%
more prefill tokens. In an earlier [A100 load study](benchmarks/data/a100.csv),
unconditional warming raised p95 by 43.7% when one worker was overloaded.
An extra request consumes compute and can displace useful KV. Measure
the impact on other users before enabling live preparation.

## Inference architecture

Deploy KVCue alongside the application gateway, either as a Python library
or a private HTTP service. The gateway owns authentication, tokenization,
session state and worker placement. **KVCue never proxies normal inference.**

```mermaid
flowchart LR
    C[Chat client] -->|Send| G[Application gateway]
    G --> R[Existing router]
    R --> A[vLLM worker A]
    R --> B[vLLM worker B]
    C -. Typing event .-> G
    G -. Register or hint .-> K[KVCue]
    K -. Load check and optional warm-up .-> A
    K -. Load check and optional warm-up .-> B
```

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

| Existing infrastructure | Integration point |
| --- | --- |
| Direct vLLM | Enable [prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/). Expose `/health`, `/metrics` and `/v1/completions` privately to KVCue. |
| Multiple workers or Dynamo | Add a `[workers.<name>]` table per addressable engine. Register the target by name. Dynamo can keep routing demand. A generic load-balanced endpoint cannot guarantee that preparation and demand meet. |
| LMCache | Leave the KV connector on the inference worker. Include retrievable KV in the decision when available. KVCue performs a normal completion and has no direct LMCache restore API. |

If workers only expose a shared frontend, first verify placement and salt
propagation. The packaged connector targets direct vLLM origins. The
Dynamo and LMCache combinations were tested separately in earlier studies.

## Python SDK

Run one controller per application event loop. Register only authorized,
already completed history, using the exact token IDs from the target model
and chat template. Keep the handle and salt in trusted server state.

```python
from kvcue import KVCue, Settings, VLLMBackend

worker = VLLMBackend("http://127.0.0.1:8000", "Qwen/Qwen3-0.6B")
cue = KVCue({"default": worker}, settings=Settings(mode="shadow"))

async def remember(tenant, prompt_ids):
    return cue.register(tenant, prompt_ids, worker="default")

async def on_typing(tenant, handle, known_cached_tokens):
    return cue.hint(tenant, handle, event="typing",
                    cached_tokens=known_cached_tokens, lead_ms=1000)
```

- On the first and subsequent inference requests, pass `cue.cache_salt(tenant)`
  as `cache_salt`. Keep the same worker, model and tokenization. A load balancer
  must preserve worker affinity. Each configured worker is a direct origin.
- A `queued` decision schedules an asynchronous load check. A successful
  warm-up calls `/v1/completions` with complete history blocks, one dummy
  suffix token and `max_tokens=1`. Its output is discarded. Check the real
  demand’s cached-token count to confirm reuse.
- Use `cue.cancel(tenant, handle)` when the user stops composing.
  Cancellation is best effort. Use `cue.forget(tenant, handle)` when a
  session ends or the history changes. This drops KVCue’s reference.
  The inference engine manages its own KV lifetime.
- Treat registration limits and hint failures as optional work. Send normal
  inference immediately. Inspect `cue.metrics(tenant)` and call
  `await cue.aclose()` at shutdown. Only tests should wait for `cue.drain()`.
- To observe final outcomes in Python, pass `on_decision=print` or your own
  synchronous callback to `KVCue(...)`. Keep it fast because it runs on the event loop.

## Admission settings

Pass [Settings](src/kvcue/core.py) to the SDK or edit [the TOML template](src/kvcue/default.toml).
Restart the service after configuration changes.

| Mode | Behavior |
| --- | --- |
| `off` | Ignore all hints. |
| `shadow` | Check smart eligibility and worker load, count would-be warm-ups, send no generation requests. |
| `smart` | Warm qualifying histories and adapt the time estimate per tenant and worker. |
| `active` | Use a fixed missing-token threshold and timing estimate with explicit cache evidence. |

```toml
[settings]
mode = "smart"
allowed_hints = ["typing", "resume"]
min_history_tokens = 7680
min_missing_tokens = 4096
min_missing_fraction = 0.5
```

| Setting | Default | How to tune |
| --- | --- | --- |
| `allowed_hints` | SDK `["typing"]` | `kvcue init` also enables `resume`. Add your own event names, remove a name to ignore it or use `[]` to disable every event. |
| `min_history_tokens` | 4,096 | Smart and shadow modes require this many full-block history tokens. |
| `min_missing_tokens` / `min_missing_fraction` | 4,096 / 0.5 | Require enough missing work to justify preparation. The fraction applies in smart and shadow modes. |
| `assume_evicted_after_seconds` | Unset | An optional registration-age heuristic for smart and shadow modes. Unknown residency otherwise skips preparation. Age is not proof of eviction. |
| `setup_ms` / `ms_per_token` | 100 / 0.015 | Initial estimate is setup plus the cost of the missing tokens. Tune on your model. |
| `timing_weight` | 0.25 | Weight of a new observed duration in the smart estimate. Zero freezes adaptation. |
| `timeout_seconds` / `cooldown_seconds` | 3 / 15 | Bound the attempt and suppress repeated events on one handle. |
| `block_size` / `max_prefix_tokens` | 16 / 32,768 | Match vLLM’s block size. Leave room in the model context for the suffix and output. |
| `max_inflight` / `per_tenant_per_minute` | 4 / 30 | Limit pending tasks globally and admitted attempts per tenant. One in flight per worker and tenant. |
| `ttl_seconds` / `handles_per_tenant` | 900 / 128 | Expire registered history and bound handle counts. The example includes global and per-tenant memory limits. |

Supply `cached_tokens` from a trusted local cache estimate. Use 0 for a known
miss. KVCue cannot infer per-prefix residency from aggregate metrics. Smart
mode checks the time budget again after reading worker load. Missing, stale
or incorrect estimates can waste work. The connector skips preparation if
running or waiting requests are visible or metrics cannot establish idle status.

## HTTP service

Use the service when your application runs in another process. Each tenant
maps to an environment variable containing a distinct bearer token. From a
shell with the same `KVCUE_APP_TOKEN` as the service, try a synthetic history
using the default shadow configuration.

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

Expect `{"decision": "queued"}`. Load checks run asynchronously. Read metrics
again to see `would_warm` or `busy`. Keep `prefix["cache_salt"]` on the server
and pass it with the real follow-up on the same worker. Send JSON and
`Authorization: Bearer <application-token>` from a trusted backend.
The service derives the tenant from the credential. Never send drafts.

| Request | Body or response |
| --- | --- |
| `POST /v1/prefixes` | `{"token_ids":[...],"worker":"default"}` → `handle` and `cache_salt` |
| `POST /v1/hints` | `{"handle":"…","event":"typing","cached_tokens":0,"lead_ms":1000}` → `decision` |
| `POST /v1/cancel` | `{"handle":"…"}` cancels pending preparation |
| `POST /v1/forget` | `{"handle":"…"}` also drops the registered history |
| `GET /v1/metrics` | Tenant counters including `queued`, `busy`, `would_warm`, `completed` and `backend_error` |
| `GET /metrics` | Optional controller-wide Prometheus scrape with a separate read-only token |
| `GET /healthz` and `GET /readyz` | Unauthenticated process and backend health checks |

Use one process per independent controller. Handles, salts, quotas and
timing estimates live in memory. A restart invalidates them. Route follow-ups
to the same controller. Keep tokens, handles and salts out of logs. Protect
the API and worker metrics on a private network. Use TLS outside loopback.
Read [vLLM’s security guidance](https://docs.vllm.ai/en/stable/usage/security/)
before running multi-tenant infrastructure. Salting is one layer of isolation.

## Logs and metrics

`kvcue init` enables text logs. In an existing `kvcue.toml`, add or edit this
table and restart `kvcue serve`. Without the table both options stay off.

```toml
[observability]
decision_log = "text"  # "json" for collectors, "off" to disable
# metrics_token_env = "KVCUE_METRICS_TOKEN"
```

The service writes one final outcome per valid hint to stdout. For example,
these three shadow decisions would produce no generation requests.

```text
INFO mode=shadow event=typing tokens=7680 decision=would_warm
INFO mode=shadow event=resume tokens=1024 decision=short_history
INFO mode=shadow event=typing tokens=8192 decision=busy
```

`queued` is the immediate API response while the worker check runs.
`would_warm` means the check passed. In smart or active mode, `completed`
means the warm-up finished. Only the subsequent inference can confirm a hit.
Logs contain the mode, configured event, full-block token count and outcome.
Unknown events appear as `other`. An unavailable count appears as `-` or JSON `null`.

**Prometheus and Grafana.** Uncomment `metrics_token_env` and supply a
distinct random bearer token of at least 32 characters to the service.
For a local test, run the export before starting the service.

```sh
export KVCUE_METRICS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
# After restarting KVCue in this environment
curl -fsS -H "Authorization: Bearer $KVCUE_METRICS_TOKEN" http://127.0.0.1:8787/metrics
```

For a [Prometheus scrape](https://prometheus.io/docs/prometheus/latest/configuration/configuration/),
mount the same token in the scraper. Replace the example target with your
private TLS endpoint and allow the scraper through your ingress policy.

```yaml
scrape_configs:
  - job_name: kvcue
    scheme: https
    authorization:
      credentials_file: /run/secrets/kvcue-metrics
    static_configs:
      - targets: ["kvcue.internal.example:443"]
```

In Grafana, use this PromQL query to chart final decisions per second.

```promql
sum by (mode, decision) (rate(kvcue_decisions_total[5m]))
```

The scrape also reports `kvcue_hints_total`, `kvcue_prepared_tokens_total`,
`kvcue_warm_seconds_total`, `kvcue_handles` and `kvcue_inflight`. Counters
reset on restart. Scrapes aggregate all tenants on one controller. For a
single tenant, use its application token with `/v1/metrics`.

## Deployment

Build the non-root image from this checkout. Mount a configuration using a
reachable HTTPS worker origin. Inside a container, loopback points to the
container itself.

```sh
git clone https://github.com/mnguetsa/kvcue.git
cd kvcue
kvcue init
# Edit kvcue.toml to point to a worker reachable from the container.
docker build -t kvcue:local .
docker run --rm --read-only --cap-drop=ALL -p 127.0.0.1:8787:8787 \
  -e KVCUE_APP_TOKEN -v "$PWD/kvcue.toml:/etc/kvcue/config.toml:ro" kvcue:local
```

### Kubernetes

The [Kubernetes example](examples/kubernetes.yaml) runs a separate, CPU-only
Deployment with one controller, an internal Service and an ingress policy.
Keep this service out of the gateway’s own readiness checks so that a KVCue
outage cannot block generation.

1. Push your tested image to your registry and replace the example image
   reference with its digest. Set the direct worker URL in `kvcue.toml`.
2. Provision Secret `kvcue-app` with key `token` from your secret manager.
   The gateway uses the same application credential. If configured, inject
   `VLLM_API_KEY` from a **separate** worker secret.
3. Use the gateway’s namespace, match its `app: inference-gateway` label,
   and configure private TLS termination or mesh mTLS. Confirm your cluster
   enforces [NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/).

```sh
kubectl create configmap kvcue-config --from-file=config.toml=kvcue.toml \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f examples/kubernetes.yaml
kubectl rollout status deployment/kvcue
```

The service name is `kvcue:8787`. Restart the Deployment after a configuration
change. For scale, assign each gateway shard a stable controller and a
disjoint set of workers. Independent replicas have separate salts, handles
and rate limits. A Service that randomly balances requests across controllers
can lose the session’s preparation state.

### Rollout and rollback

Start in shadow mode. Check readiness and the rates of rejected, cancelled,
failed and completed attempts. Canary smart mode on a small cohort with
verified misses. Compare TTFT, p95 for unhinted traffic, throughput and GPU
cost against the same routing policy with hints off. If latency or cost
regresses, stop emitting hints immediately and restart in `off` mode.
For a version rollback, restore the previous configuration and image
together. Re-register active histories after any restart.

## Verification

- `python examples/cpu_cache.py` checks real KV reuse and next-token agreement
  on a tiny random Qwen3 model. Tested with `torch==2.9.1` and
  `transformers==4.57.3`, installed separately.
- `python examples/verify_vllm.py` sends three synthetic completions to an
  isolated idle staging worker. Enable prefix caching, prompt token details
  and 16-token blocks. The probe requires a same-tenant hit and a different-
  tenant miss. See [the example](examples/verify_vllm.py) for environment variables.
- `make trace` downloads and verifies the public Trace A file, then writes
  `runs/qwen/report.md` and `summary.json`. Use `make trace ARGS="--quick --out runs/quick"`
  for one seed. Pick a fresh output directory for each run. The replay is a
  separate CPU model with simulated hints, service times and cache limits.
  It does not execute this SDK or measure live production performance.

## Development

Clone the repository for the examples and benchmarks. Use [uv](https://docs.astral.sh/uv/)
and Python 3.11 or newer. Run `make check`
for offline fixtures and linting, `make smoke` for the installed service
against a loopback test worker, and `make build` for the wheel and source
distribution. The first dependency sync uses the network. Benchmarks and
model dependencies stay outside the package.

Keep raw traces, credentials, worker addresses and generated runs out of Git.
Preserve private scopes and matched demand schedules. Report hardware,
simulation and proposed deployment behavior separately.
