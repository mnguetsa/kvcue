# Why shared KV raised time to first token

The [shared cache](shared-cache.md) saved prefill work, but requests often
waited through several model steps to use a shared prefix. At about 39.5
requests/s on seed 42, p95 TTFT rose from **79.989 to 154.946 ms**. Most
of the extra wait happened **before the first scheduled model batch**.
Reducing overlap with other requests almost eliminated the gap.

## Where the time went

Each variant replayed the same 1,000 arrivals and prompts on two simulated
workers. BLIS records [scheduling delay](https://github.com/inference-sim/inference-sim/blob/v0.26.3/sim/engine_driver.go#L1063-L1079)
from arrival until the first batch containing the request is scheduled.
That interval includes waiting for a worker, cache lookups and dependencies
on transfers. Subtract it from each request's TTFT to get the rest of the
wait. Means of these intervals add up to mean TTFT, subject to rounding.
Percentiles can describe different requests, so we compare p95 separately.

| Seed 42, mean per request | A · Local | B · Shared | B − A |
| --- | ---: | ---: | ---: |
| Arrival to first scheduling | 24.376 ms | 49.262 ms | +24.886 ms |
| First scheduling to first token | 37.683 ms | 36.676 ms | −1.007 ms |
| Total TTFT | 62.059 ms | 85.938 ms | +23.878 ms |

Only 106 of 1,000 requests reused shared disk tokens, yet they accounted
for **all 50 slowest requests** in B. For those same 50 IDs, mean TTFT
was 64.288 ms in A and 174.406 ms in B. Of these, 36 already had a local
hit in A and 18 issued multiple reads in B. Selecting the slowest requests
in B describes the tail. It cannot estimate a typical hit's causal cost.

| Stage for B's slowest 50 | Mean elapsed |
| --- | ---: |
| Arrival to first shared read submission | 42.207 ms |
| First submission to last read completion, including gaps | 40.532 ms |
| Last read completion to first scheduling | 54.638 ms |
| First scheduling to first token | 37.028 ms |

For example, request **133** landed on worker 1 in both runs. A reused
144 local tokens and returned its first token at 74.842 ms. B reused 240
shared tokens. Its three reads ran from submission to completion at
35.424–60.978, 83.536–107.855 and 140.337–168.513 ms after arrival.
The worker first scheduled it at 231.967 ms. Its first token arrived at
264.935 ms, including 63.454 ms between the last read and scheduling.

## What changed the gap

The [replay command](runbook.md#7-diagnose-ttft) runs 12 conditions for each
seed from 42 through 46. All 60 replays completed all 1,000 requests without
preemption. Spacing multiplies arrival timestamps and preserves the prompts,
order and output lengths. The one-token control preserves original arrivals
and prompts while shortening generation. Each row compares A and B on the
same input. Ranges give the smallest and largest paired p95 gaps across seeds.

| Workload | A p95, seed 42 | B p95, seed 42 | B − A, seed 42 | B − A, five seeds |
| --- | ---: | ---: | ---: | ---: |
| Original | 79.989 ms | 154.946 ms | +74.957 ms | +74.957 to +80.372 ms |
| 2× spacing | 69.506 ms | 101.224 ms | +31.718 ms | +31.718 to +62.414 ms |
| 4× spacing | 59.249 ms | 69.640 ms | +10.391 ms | +10.036 to +12.268 ms |
| 10× spacing | 48.900 ms | 50.751 ms | +1.851 ms | +1.652 to +1.851 ms |
| One output token | 48.950 ms | 50.099 ms | +1.149 ms | +1.099 to +1.275 ms |

Two storage controls use the original workload.

- **10× read bandwidth.** The [coefficient override](../configs/diagnostics/fast-read/coefficients/cost-model-offload-tiers.yaml)
  raises the simulated read rate from 7,000 to 70,000 bytes/µs. On the
  [two-request probe](../configs/traces/cross-worker.json) the same 40 MiB
  job fell from 5.992 to 0.869 ms. Under load B's p95 was 157.993 ms on
  seed 42. The change from standard B ranged from −1.276 to +3.047 ms
  across seeds. Faster reads alone did little to reduce the wait.
- **Offline store.** With lookups returning misses, B still reached
  100.294 ms on seed 42, 20.305 ms above A. The connector still performs
  lookups and schedules writes before the store rejects them. This shows
  overhead even without successful retrieval. It cannot isolate write cost.

## Interpretation and limits

BLIS [resolves lookups and collects jobs at scheduling boundaries](https://github.com/inference-sim/inference-sim/blob/v0.26.3/engines/vllm/core/vllm/offloadtiers.go#L29-L44).
The [driver](https://github.com/inference-sim/inference-sim/blob/v0.26.3/sim/engine_driver.go#L827-L840)
can also [defer copies until compute finishes](https://github.com/inference-sim/inference-sim/blob/v0.26.3/sim/engine_driver_handoff.go#L52-L70).
As other requests keep generating tokens, a demand lookup, one or more
reads and admission can span multiple steps. This explains why reducing
overlap helps so much more than increasing read bandwidth in this simulation.

The timestamps cannot separate every queue, staging copy and scheduler
decision. Cache contents and placement also respond to timing. The same
load-based router changed worker for 324 of 1,000 requests on seed 42.
These runs measure the whole configuration in BLIS, with no client hints.
They do not establish hardware latency or a benefit from prefetching.

A useful next test is to start retrieval ahead of arrival and record whether
the prefix is ready when the worker would otherwise schedule the request.
Compare against recomputing on the same worker, including the cost of unused
prefetches.
