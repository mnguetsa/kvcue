# Milestone 7 · Validation with LMCache, vLLM and NVIDIA Dynamo

This page records the earlier shared-cache study. The [current
worker-local study](worker-local.md) keeps the LMCache instances
independent. The A100 results below do not measure that configuration.

**Research question.** When a serving stack already shares KV and routes
by locality and load, how much does advance information from clients add
over normal retrieval and server prediction?

**First hardware result.** On two A100s, client hints reduced mean
per-seed p95 TTFT by 5.9% versus shared retrieval alone when the owner
was busy. Cross-client p95 increased by 8.0%. Local-only routing had
the lowest p95 in both scenarios. Keep hints experimental pending
independent replication and review of unhinted requests.

## Evidence by experiment

| Stage | What to inspect | What remains untested |
| --- | --- | --- |
| [7.1 · Mocker](mocker.md) | Live Dynamo routes, queue samples, simulated local hits and streamed TTFT | Shared storage, client hints and model execution |
| [7.2 · CPU cache](cpu-cache.md) | LMCache publication, host prefetch, external reuse, private misses and token equality | Concurrent workers, routing and performance |
| [7.3 · DynoSim](dynosim.md) | Modeled latency and prefix locality for one, two and four replicas | Physical timing, shared retrieval and hints |
| [7.4 · Physical validation](#74--physical-validation) | Live two-A100 serving with Dynamo, vLLM and LMCache | Independent replication and networked storage |

### Results on local resources

- **7.1.** With pressure on the owner, the KV router sent 476 of 480
  foreground requests to the alternate worker. Median per-seed p95 TTFT
  was 61.25 ms versus 2,231.38 ms for round-robin. The full-prefix
  hit count was identical. Without pressure, both were close to 30 ms.
- **7.2.** Three independent runs with the tiny untrained Qwen3 checkpoint
  passed. The target reused 64 tokens with and without a hint. Every
  cold control and mismatched tenant or revision lookup missed. This
  checks correctness with sequential workers.
- **7.3.** Both offline stacks completed 36 configurations. With four
  H100 replicas, modeled cross-client p95 was 0.4145 ms with Dynamo and
  0.7718 ms with round-robin. The two runtimes also differ in minimum
  decode time. These analytical values exclude HTTP and hardware delays.
- **7.4.** All six schedules matched across the routing experiments
  and the saved 24-arm plan. The Mac supported offline checks. The
  measurements below came from a dedicated Linux GPU host.

The [earlier CPU result](cpu-transport.md) used Transformers directly. The
[BLIS policy](../simulation/policies.md#final-demand-decision) stays frozen. The same
[workload generator](../../src/kvcue/serving/plan.py) supplies 7.1, 7.3
and 7.4. The CPU check uses short deterministic inputs to test correctness.

## 7.4 · Physical validation

The host had two 40 GiB A100 SXM4 devices, driver 580.159.03,
60 vCPUs and 196 GiB of RAM. It ran Ubuntu 24.04.1, Python 3.12.3
and Docker 29.6.1. The [deployment](deployment.md) used the same
Qwen3-0.6B BF16 snapshot in each fresh container. The shared store
was a RAM-backed filesystem on this host. The short smoke tests
are excluded from the following figures.

### Cross-client sharing

The table gives the arithmetic mean of three per-seed percentiles in
milliseconds. Each seed (67, 68 and 69) contributed 160 requests per
arm. Counts are totals across all three seeds. The TTFT objective
was 150 ms.

| Arm | p50 | p95 | p99 | Full prefix hits | Within objective | Routed to B | B L2 chunks | B external tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local only | 58.00 | 73.23 | 100.84 | 456 | 480 | 234 | — | 0 |
| Shared | 83.57 | 108.54 | 176.39 | 480 | 469 | 224 | 46 | 11,776 |
| Server prediction | 83.29 | 114.53 | 163.34 | 480 | 471 | 234 | 50 | 12,800 |
| Client hints | 82.95 | 117.19 | 162.38 | 480 | 469 | 225 | 50 | 11,776 |

The client arm made 123 successful advance requests. In 47 cases a
timely warm coincided with the same prefix, the intended route and full
reuse. Shared retrieval already covered every prefix. Both arms
consumed the same total number of external tokens on B. Local-only
serving had 24 misses on B and the lowest p95 in every seed. This
workload has only eight distinct public prefixes and enough GPU
capacity to retain them. It does not isolate the cost of each
connector operation or establish a benefit for larger models.

### Busy owner

Worker A held the prefix and received 132 additional requests per
run. The peak queue on A reached 95 to 100 requests in every run.
This tests severe overload. The same aggregation and 150 ms objective
apply here.

| Arm | p50 | p95 | p99 | Full prefix hits | Within objective | Routed to B | B L2 chunks | B external tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local only | 62.91 | 83.10 | 1,795.29 | 432 | 471 | 471 | — | 0 |
| Shared | 90.47 | 194.60 | 1,980.42 | 480 | 422 | 467 | 96 | 24,576 |
| Server prediction | 89.66 | 203.90 | 2,020.49 | 480 | 421 | 467 | 96 | 24,576 |
| Client hints | 90.20 | 183.10 | 1,932.31 | 480 | 425 | 468 | 98 | 24,576 |

Client hints beat both shared alternatives on p95 in all three seeds.
Of 123 positive warms, 94 coincided with timely completion, routing
to B and full prefix reuse. Both the client and shared-only arms
consumed 24,576 external tokens on B. The timing advantage is consistent
with moving some work before demand. These counters cannot identify
the effect of an individual hint.

Across all four arms, the 47 foreground requests that stayed on A took
1.47 to 2.06 seconds to receive a first token. The 1,873 sent to B all
took less than 245 ms. This separation explains the high p99 even
when p95 was low. In the client arm, 5 of the 66 requests without
hints stayed on A, compared with 1 of 66 under shared retrieval alone.
With just 22 unhinted requests per seed, the second slowest determines
p95. Two such requests stayed on A in each of seeds 68 and 69, raising
unhinted p95 to 1,490.83 and 1,675.50 ms. The samples are too small
to establish how often this happens.

### Paired results and limits

Each entry is client p95 minus the comparator's p95 in milliseconds.
Negative values favor hints. Differences use unrounded measurements.
Three seeds on one machine give a descriptive range.

| Scenario | Comparator | Seed 67 | Seed 68 | Seed 69 | Mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Cross-client | Shared | +25.73 | −2.61 | +2.84 | +8.65 |
| Cross-client | Server prediction | −0.45 | +2.19 | +6.25 | +2.66 |
| Busy owner | Shared | −10.95 | −15.00 | −8.56 | −11.51 |
| Busy owner | Server prediction | −15.62 | −19.59 | −27.21 | −20.81 |

All 3,840 foreground and 1,584 background requests completed with
verified prompt IDs and streamed token timestamps. There were no
prefetch errors. All 24 private controls passed. In each of 18 shared
runs the isolated public probe loaded one chunk from L2 and B reported
256 cached tokens. All six local controls missed. These checks cover
synthetic scopes only.

The maximum per-run p95 submission lag was 3.36 ms across cross-client
runs and 22.56 ms under pressure. Background p95 lag reached 35.24 ms.
TTFT starts at actual submission. The open-loop replay fixes intended
arrivals, with some timing variation between arms. Inspect tail latency
and unhinted traffic again on independent runs before enabling hints
by default. A larger model, longer prefixes or different storage costs
could change the trade-off.

The 2026-12-31 study matched all six saved schedules and the planned
arm order. The following SHA-256 digests identify the benchmark source,
container image and original compressed results. The source digest
covers the deployed Python files, including uncommitted changes.

| Artifact | SHA-256 |
| --- | --- |
| Study source | `41adc21e88892d5dc3a1911ef0c2f1a68ac1a7adbf641528378321feca985003` |
| Runtime image | `1f14c8c30c9d67b1d34ffd9df2b56749280c3387614360c5a83105b56788f315` |
| Results archive | `fa342373aa8269871014db7b78a0a8f7ff06a55818f753c5ea48f3dd7aafc92d` |

[Run the experiment](runbook.md#15-run-the-two-worker-serving-experiment)
or [inspect the deployment](deployment.md). The
[paired study driver](../../scripts/serving/study.py) runs on an approved
Linux machine with two dedicated NVIDIA GPUs. It does not rent hardware.

## What the driver implements

- The [default plan](../../configs/serving/paired.json) uses eight synthetic
  clients, 160 foreground requests, 512-token prefixes, 16-token suffixes,
  at most eight output tokens and two arrivals every 100 ms. It sends
  integer token IDs directly. The publisher, controls and each scenario
  use distinct synthetic inputs. No application prompts are required.
- A new container starts for every combination of scenario, seed and
  arm. The driver shuffles arm order reproducibly and checks the same
  image ID throughout the study. A and B in the results table below
  denote experimental arms. Worker A is always the source, worker B the
  alternate. Their IDs are discovered separately at every launch.
- [Probes](../../src/kvcue/serving/probes.py) first publish one complete
  256-token chunk on A. In shared mode, they require a positive LMCache
  L2 load on B and at least one chunk of reported reuse on B. In every
  arm, the probes try two distinct private scopes against another scope's
  prefix on both workers. An observed private leak stops the study.
  Missing counters leave isolation unverified. Only synthetic public
  data enters the performance trials.
- Worker A then receives the initial prefixes. In `cross-client` a
  separate publisher produced all eight public prefixes. In `busy-owner`
  each of eight clients previously used two prefixes. Every 800 ms a
  burst of 12 additional requests targets A, with up to 96 output tokens
  each. Each worker allows eight active sequences. A burst is an attempt
  to create contention. Queue samples determine whether it succeeded.
- The [scheduler](../../src/kvcue/serving/run.py) sends foreground demand
  without a worker pin. It runs pressure and prefetch in separate pools.
  The foreground and pressure pools each allow 160 simultaneous requests.
  This fits the entire default trace, including 132 pressure requests
  for the busy owner. Larger traces can saturate the driver. Inspect
  both submission lags before interpreting a latency difference.
  The alternate worker is the fixed warm target for both predictors.
  Both share the same 256 MiB/s limit, 320 MiB burst, two concurrent
  operations, one per client, 500 ms lifetime and duplicate suppression.
  A 512-token BF16 prefix reserves 56 MiB. The ledger records reservations,
  plus completion and found-key counts. Those reservations are estimates.
- The [workload](../../src/kvcue/serving/plan.py) includes simultaneous,
  late, absent and abandoned signals. Client lead defaults to 100 ms,
  with selected 1 ms signals. The server predictor uses prior arrival
  gaps and the last prefix, with its own fixed 100 ms lead. Only the
  report joins predictions to future request IDs. The offered arrival
  schedule is independent of response time.

The [Dynamo client](../../src/kvcue/serving/dynamo.py) requests
[worker and token metadata](https://docs.nvidia.com/dynamo/additional-resources/nvidia-request-extensions-nvext).
It times the first streamed generated token or nonempty text after
actual submission. It records the timing source, checks any returned
prompt IDs and saves neither request tokens nor output text. The
[LMCache client](../../src/kvcue/serving/lmcache.py) checks the API schema,
submits an asynchronous warm and polls with a bounded timeout. The
live experiment uses trusted local fixture identities. A public gateway,
client authentication and production tenant permissions remain future work.

## Intended production roles

| Component | Responsibility |
| --- | --- |
| KVCue Python gateway | Authenticate hints, resolve authorized prefix handles, estimate lead time, decide whether and where to warm KV and enforce a shared byte budget |
| NVIDIA Dynamo | Choose the serving worker at actual demand using local prefix overlap and in-flight work |
| vLLM | Serve the prompt, check usable prefix state and compute any missing tokens |
| LMCache MP | Store and retrieve chunks via `LMCacheMPConnector`, including an optional early load from shared L2 into the target node's L1 host memory |

[Dynamo's router](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/kv-aware-routing)
already considers both locality and load. The
[documented vLLM integration](https://docs.nvidia.com/dynamo/kv-offload/integrations)
only indexes connector events for worker-local blocks. Shared or remote
pool events are dropped. Never assume that writing a prefix into shared
storage makes it a local hit in the router. Verify which local events
are emitted by the selected versions. Keep the final route independent
of the hint so that a wrong target or a change in load is measurable.

## Admission and demand protocol

```text
Hint     → KVCue gateway → target LMCache server → shared L2 → target L1
Request  → Dynamo KV router → selected vLLM worker → normal connector lookup
Outcome  → join hint target, actual route, reused tokens, timings and bytes
```

Use two independently routable vLLM replicas, one per LMCache
instance, separate [L1 host caches and a common L2 store](https://docs.lmcache.ai/mp/l2_storage/index.html).
When two workers share one L1, label that as a node-wide warm-up and
measure it separately. It cannot isolate target-specific placement.

1. Pin compatible Dynamo, vLLM, LMCache, model, tokenizer, chunk size and
   KV layout versions. Check the installed server's API schema and run
   a one-chunk storage and retrieval test before enabling hints. A Dynamo
   image may bundle a different LMCache release from the online docs.
2. Before accepting real traffic, resolve a short-lived prefix handle server-side. Restrict cross-client
   reuse to explicitly shared public prefixes. Keep private scopes, tags
   and cache salts isolated and consistent from store through inference.
   Clients cannot provide raw cache keys or call the management endpoint.
3. For an admitted hint, use the internal
   [LMCache prefetch API](https://docs.lmcache.ai/mp/http_api.html#cache-objects-and-prefetch)
   on the selected instance. `POST /cache/prefetches` accepts the
   registered `model_name`, `world_size` and exact `token_ids` with
   matching `cache_salt` and `tags`. The pinned
   [MP connector](https://github.com/LMCache/LMCache/blob/v0.5.8/lmcache/integration/vllm/lmcache_mp_connector.py#L2003-L2026)
   adds the engine revision to the cache key. The GPU client sends the
   same `tags.revision` on every warm, including the readiness probe.
   Only full chunks can be warmed.
   Bound in-flight bytes, deduplicate equivalent hints and skip expired
   work. Record a no-op separately. If unsupported, mark the arm
   unavailable. Never substitute a synthetic generation request.
4. A single observer polls `GET /cache/prefetches/{request_id}` and
   records the first completion, which consumes that result. The API
   reports work from L2 and can skip already resident chunks. A completed
   warm-up leaves chunks unlocked. It guarantees neither residency at
   demand nor GPU installation. Charge late and abandoned work too.
5. Send the actual request through Dynamo on schedule even if the
   prefetch is incomplete, missed, or failed. Check the selected worker,
   observed cache tier and actual reused tokens. Normal demand lookup and
   prefill remain available. Track transfers that helped a later request
   separately from those that helped the intended one.

## Matched comparisons

| Arm | Router | Storage | Advance signal |
| --- | --- | --- | --- |
| A · `local` | Dynamo KV-aware | Local vLLM KV | None |
| B · `shared` | Dynamo KV-aware | LMCache shared | None |
| C · `server` | Dynamo KV-aware | LMCache shared | History-only server predictor |
| D · `client` | Dynamo KV-aware | LMCache shared | KVCue client hints |

**D versus B** measures what early reads add to ordinary shared routing.
**D versus C** measures the value of client information. **B versus A**
isolates shared storage. Keep routing, offered demand, initial state and
capacity matched. Give C and D the same admission rule, transfer budget,
target selector and concurrency limits. Record actual speculative bytes
as well as the cap. A comparison of Dynamo with a different router would
require another control.

## Evidence required for official results

Review the two separate scenarios before mixing traffic.

- **Cross-client reuse.** Client A publishes a public prefix. Client B
  submits a distinct suffix to another worker. Repeat with private scope
  as a negative control and require zero cross-client private reuse.
- **Busy owner.** Worker A holds the local prefix and a long queue.
  Worker B has spare capacity. Warm B from shared storage and record
  whether Dynamo chooses B, whether it reuses those chunks, and what
  happens to requests without hints.

Replay identical arrivals from multiple clients, including late, concurrent,
cancelled and abandoned hints. Measure p50/p95/p99 TTFT from actual prompt
submission, preparation lead and duration, queue time, per-tier reads,
host-to-device time, prefill tokens saved, unused bytes, evictions and
goodput at a fixed SLO. Break out unhinted traffic and report per-seed
differences with uncertainty. A successful prefetch API response alone
does not count as a useful hit.

The [offline report](../../src/kvcue/serving/report.py) verifies the trace,
arm, publication, warm charges, selected worker, counters and timestamps.
It reports per-seed TTFT percentiles, errors, driver lag, TTFT goodput,
unhinted p95, queue observations, alternate routes and LMCache evidence.
Differences are descriptive. A match means a timely positive warm, the
same prefix, the intended route and reported reuse. A worker could have
had the blocks already. This does not establish a causal hit.

The LMCache prefetch API can find a chunk already present in host L1.
The report counts positive replies separately from the completed L2
chunk loads on B. That counter includes ordinary demand and advance
reads during the replay. The vLLM external token counter measures
consumption, including reuse from L1. A missing counter appears as a
dash. None of these counters links a specific shared read to a later hit.

The report cannot establish physical network bytes, per-request GPU
copy time, later reuse of abandoned work or precise wasted bytes. The
shared filesystem is RAM-backed on one host. Direct tier attribution,
calibrated load, independent replication and review remain necessary
before publishing claims. See the [release criteria](../archive/release-roadmap.md).
