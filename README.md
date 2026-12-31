<h1 align="center">KVCue</h1>

<p align="center">
  <strong>Selective KV Cache Prefetching for Long-Context LLM Conversations</strong>
</p>

<p align="center">
  <a href="https://github.com/mnguetsa/kvcue/actions/workflows/test.yml"><img src="https://github.com/mnguetsa/kvcue/actions/workflows/test.yml/badge.svg?branch=main" alt="Test and package on main"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.2.0rc2-6f42c1" alt="Version 0.2.0rc2"></a>
  <a href="#install"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11 or newer"></a>
  <a href="#admission-settings"><img src="https://img.shields.io/badge/default-shadow%20mode-0f766e" alt="Shadow mode by default"></a>
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#inference-architecture">Architecture</a> ·
  <a href="#deployment">Deployment</a>
</p>

<p align="center">
  ⭐ If you find KVCue useful, <a href="https://github.com/mnguetsa/kvcue">give it a star on GitHub</a>.
</p>

KVCue is a Python SDK and optional HTTP service that helps **vLLM** prepare
the key-value (KV) cache for a long conversation while the user types.
The draft stays on the client. Normal inference never waits for KVCue.

## How it works

1. **Register the history.** Your application registers the previous prompt’s
   token IDs and target worker. KVCue keeps the tokens in memory and returns
   a handle. The worker manages the KV cache.
2. **Check a hint.** On a [typing or resume event](#frontend-integration),
   the backend sends the handle, estimated cache coverage and time until
   submission. KVCue checks the missing history, time budget and worker load.
   The default `shadow` mode records the decision and stops here.
3. **Warm the prefix.** In `smart` mode, KVCue can ask an idle worker to
   generate one token. KVCue discards the output. vLLM can reuse the cached
   computation when the same worker receives the matching prefix and cache salt.

KVCue [calls vLLM directly](src/kvcue/vllm.py). **NVIDIA Dynamo** can route
normal requests, and **LMCache** can store KV blocks in host memory for
vLLM to restore. Both are [optional components](#inference-architecture).

In a replay of Alibaba Qwen conversations, selective prefetching reduced
mean time to first token by **11.0%** across 1,419 long-history follow-ups
and by **21.0%** for the subset with fully evicted histories.
In six controlled A100 comparisons, preparing an evicted 7,680-token history
saved **115 ms** on average. [See the conditions and limits](#results).

<details>
<summary>Contents</summary>

[How it works](#how-it-works) · [Install](#install) · [Quickstart](#quickstart) · [Results](#results) ·
[Architecture](#inference-architecture) · [Frontend integration](#frontend-integration) ·
[Python SDK](#python-sdk) · [Admission settings](#admission-settings) ·
[HTTP service](#http-service) · [Logs and metrics](#logs-and-metrics) · [Deployment](#deployment) ·
[Kubernetes](#kubernetes) · [Verification](#verification) · [Development](#development)

</details>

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

We count a follow-up as **long history** when it shares at least **7,680
input tokens** with the preceding turn, measured in complete 16-token blocks.
A long first prompt does not qualify. The metric is time from submission
to the first generated token (TTFT). Earlier experiments informed the
admission policy. The packaged release still needs a live workload benchmark.

### Qwen conversation replay

The CPU simulation replayed [Alibaba Qwen Trace A](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)
in its original order to preserve queueing and cache pressure. Only the
**1,419 qualifying follow-ups across 675 conversations** contribute to the
results below, including turns that received no hint.

| Follow-ups | Mean TTFT without hints | With selective prefetching | Mean reduction | p95 reduction |
| --- | ---: | ---: | ---: | ---: |
| All long histories | 349.90 ms | 311.82 ms | **11.0%** | 1.83% |
| Fully evicted subset | 539.10 ms | 428.00 ms | **21.0%** | 0.64% |

About 478 follow-ups per run met the eviction condition. Their previous turn
had finished, but the worker reused zero tokens in the no-hint run. Both
policies scored the same turns. Gains were concentrated in the mean.
The estimated p95 change for the evicted subset was consistent with no change.

The model simulated one second of notice, 90% hint accuracy and 10% abandoned
starts. Percentages average the changes within [ten paired runs](benchmarks/data/qwen-long.csv)
of one trace, so they can differ slightly from ratios of the displayed means.

### Controlled A100 tests

Two idle A100 40 GB workers ran Qwen3-0.6B with vLLM and a private LMCache
host cache per worker. The [experiment driver](https://github.com/mnguetsa/kvcue/blob/a1d5f038d125d672a3607962c8acb178a7b382d0/scripts/serving/history.py#L26-L114)
sent requests through NVIDIA Dynamo and explicitly selected the worker.
Each pair used the same follow-up and submission deadline. We alternated
which worker received the hint.

| 7,680-token history | Pairs | Mean TTFT without preparation | With preparation | Mean reduction |
| --- | ---: | ---: | ---: | ---: |
| Evicted from GPU and host | 6 | 190.81 ms | 75.35 ms | **60.5%** |
| Already resident | 2 | 80.14 ms | 75.92 ms | 5.3% |

In all six fully evicted pairs, LMCache restored zero tokens. The worker
recomputed the prefix in advance, so the follow-up could reuse all 7,680
tokens on the GPU. Preparation took 177–187 ms and finished before
submission with 1, 3 or 10 seconds of notice. The resident sample is too
small to establish a reliable benefit.
Two [partial host restores](benchmarks/data/history.csv) are outside both
conditions. On a busy worker, extra preparation can delay other requests.

## Inference architecture

Deploy KVCue alongside the application gateway, either as a Python library
or a private HTTP service. The gateway owns authentication, tokenization,
session state and worker placement. **KVCue never proxies normal inference.**

```mermaid
flowchart LR
    C[Chat client] -->|Send| G[Application gateway]
    G --> R["Router (e.g. NVIDIA Dynamo)"]
    R --> A[vLLM worker A]
    R --> B[vLLM worker B]
    A <-->|optional| LA[LMCache A]
    B <-->|optional| LB[LMCache B]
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
| [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/router-design) (optional) | Keep Dynamo on the normal inference path. Configure a direct `[workers.<name>]` endpoint for each vLLM worker and register the target by name. KVCue does not ask Dynamo to select or pin a worker. |
| [LMCache](https://docs.lmcache.ai/kv_cache/cpu_ram.html) (optional) | Configure the KV connector on the vLLM worker. vLLM handles restores through that connector. KVCue uses the application’s cache estimate and never queries LMCache directly. |

If you use a shared frontend, verify worker placement and cache-salt
propagation. A follow-up routed elsewhere can miss the warmed prefix.

## Frontend integration

Send activity events to **your application backend**. In this example,
your app implements `POST /api/chat/activity` using its existing session
and CSRF protection. The browser sends only a conversation ID and an event.
Keep the KVCue bearer token, handle, cache salt and token IDs on the server.

This JavaScript example assumes a `<form id="chat">` with a `name="message"` field.
It sends `typing` once when the draft becomes nonempty and `cancel` when
the user clears it. Your existing submit handler sends the message immediately.

```js
function bindChatHints(form, conversationId, csrfToken, reopened = false) {
  const input = form.elements.namedItem("message");
  const listeners = new AbortController();
  const options = { signal: listeners.signal };
  let lastHint = null;

  function notify(event) {
    if (event === lastHint) return;
    lastHint = event === "cancel" ? null : event;
    void fetch("/api/chat/activity", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": csrfToken },
      body: JSON.stringify({ conversationId, event }),
    }).catch(() => {}); // Hints are optional. Message delivery is independent.
  }

  if (reopened) notify("resume");
  input.addEventListener("input", () => {
    if (input.value.trim()) notify("typing");
    else if (lastHint) notify("cancel");
  }, options);
  form.addEventListener("submit", () => { lastHint = null; }, options);

  return () => {
    listeners.abort();
    if (lastHint) notify("cancel");
  };
}

// Pass true to send a resume hint when reopening a conversation.
const form = document.querySelector("#chat");
const unbind = bindChatHints(form, conversationId, csrfToken, true);
// Call unbind() before switching conversations or removing the form.
```

**Backend handling.** Authenticate the user, verify conversation ownership
and look up the handle registered after the previous turn. Skip hints if
there is no current handle. Map only these events to the [KVCue API](#http-service).

| Browser event | Backend action |
| --- | --- |
| `typing` or `resume` | Send `POST /v1/hints` with the handle, event and server estimates of `cached_tokens` and `lead_ms`. |
| `cancel` | Send `POST /v1/cancel` with just the handle. Cancellation is best effort. |

Omit `cached_tokens` when residency is unknown. Use `0` only for a known
miss. The `kvcue init` configuration enables both hint events in shadow
mode. For the Python SDK, set `allowed_hints=("typing", "resume")` to
enable both. Check [decision logs](#logs-and-metrics) for `would_warm`
or the reason KVCue skipped preparation.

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
| `smart` | Skip ineligible hints, check worker load and adapt the time estimate per tenant and worker. |
| `active` | Use a fixed missing-token threshold and timing estimate with explicit cache evidence. |

**A long history can still be skipped.** With the settings below, an
8,192-token history with 6,144 tokens already cached has only 2,048 missing.
Smart mode returns `resident_or_short` and sends no prefetch. With all 8,192
tokens missing and enough notice, it can return `queued` and check the worker.
If the worker is busy, the [final log](#logs-and-metrics) says `busy` and
KVCue skips the warm-up. Without a residency estimate, the default decision
is `unknown_residency`.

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
- `make trace` verifies Trace A and replays the full arrival stream on CPU.
  The long-history report and paired measurements go to `runs/qwen/report.md`
  and `runs/qwen/qwen-long.csv`. The 7,680-token reporting threshold is
  independent of the configurable admission thresholds. The simulator uses
  its own model of service time and cache limits.
- Use `make trace ARGS="--quick --out runs/quick"` for one seed. Pick a fresh
  output directory for each new run. To regenerate the long-history results
  from saved simulation diagnostics in `summary.json`, run
  `make trace ARGS="--report-only --out runs/qwen"`.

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
