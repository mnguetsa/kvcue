# Milestone 7 · GPU experiment with LMCache, vLLM and NVIDIA Dynamo

**Research question.** When a serving stack already shares KV and routes
by locality and load, how much does advance information from clients add
over normal retrieval and server prediction?

**The driver and launch configuration are implemented. The live GPU
experiment is blocked.** The available Mac failed host preflight before
any container started. Offline tests exercise all four arms with synthetic
HTTP responses. No GPU measurements or official conclusions are available.
The [CPU result](hardware.md) used a local file and Transformers. The
[simulator](policies.md#final-demand-decision) is frozen.

[Run the experiment](runbook.md#15-run-the-two-worker-serving-experiment)
or [inspect the deployment](serving-deploy.md). The
[paired study driver](../scripts/serving/study.py) runs on an approved
Linux machine with two dedicated NVIDIA GPUs. It does not rent hardware.

## What the driver implements

- The [default plan](../configs/serving/paired.json) uses eight synthetic
  clients, 160 foreground requests, 512-token prefixes, 16-token suffixes,
  at most eight output tokens and two arrivals every 100 ms. It sends
  integer token IDs directly. The publisher, controls and each scenario
  use distinct synthetic inputs. No application prompts are required.
- A new container starts for every combination of scenario, seed and
  arm. The driver shuffles arm order reproducibly and checks the same
  image ID throughout the study. A and B in the results table below
  denote experimental arms. Worker A is always the source, worker B the
  alternate. Their IDs are discovered separately at every launch.
- [Probes](../src/kvcue/serving/probes.py) first publish one complete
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
- The [scheduler](../src/kvcue/serving/run.py) sends foreground demand
  without a worker pin. It runs pressure and prefetch in separate pools.
  The alternate worker is the fixed warm target for both predictors.
  Both share the same 256 MiB/s limit, 320 MiB burst, two concurrent
  operations, one per client, 500 ms lifetime and duplicate suppression.
  A 512-token BF16 prefix reserves 56 MiB. The ledger records reservations,
  plus completion and found-key counts. Those reservations are estimates.
- The [workload](../src/kvcue/serving/plan.py) includes simultaneous,
  late, absent and abandoned signals. Client lead defaults to 100 ms,
  with selected 1 ms signals. The server predictor uses prior arrival
  gaps and the last prefix, with its own fixed 100 ms lead. Only the
  report joins predictions to future request IDs. The offered arrival
  schedule is independent of response time.

The [Dynamo client](../src/kvcue/serving/dynamo.py) requests
[worker and token metadata](https://docs.nvidia.com/dynamo/additional-resources/nvidia-request-extensions-nvext).
It times the first streamed generated token or nonempty text after
actual submission. It records the timing source, checks any returned
prompt IDs and saves neither request tokens nor output text. The
[LMCache client](../src/kvcue/serving/lmcache.py) checks the API schema,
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
   matching `cache_salt` and `tags`. Only full chunks can be warmed.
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

The [offline report](../src/kvcue/serving/report.py) verifies the trace,
arm, publication, warm charges, selected worker, counters and timestamps.
It reports per-seed TTFT percentiles, errors, driver lag, TTFT goodput,
unhinted p95, queue observations, alternate routes and LMCache evidence.
Differences are descriptive. A match means a timely positive warm, the
same prefix, the intended route and reported reuse. A worker could have
had the blocks already. This does not establish a causal hit.

The report cannot establish physical network bytes, per-request GPU
copy time, later reuse of abandoned work or precise wasted bytes. The
shared filesystem is RAM-backed on one host. Direct tier attribution,
calibrated load, independent replication and review remain necessary
before publishing claims. See the [release criteria](release-roadmap.md).
