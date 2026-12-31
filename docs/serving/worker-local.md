# KVCue with worker-local KV caches

**Current design.** Full KVCue combines vLLM GPU prefix caching, a
private LMCache host cache on each worker, NVIDIA Dynamo KV-aware
routing and client hints. Each worker can read only its own KV. Workers
publish locality and load metadata to the router. No shared KV store,
cross-worker KV copy or peer lookup is part of this design.

**Evidence so far.** The [A100 experiment](shared-hardware.md) tested local GPU
caching with Dynamo and no hints. Its LMCache arms all used shared
storage. The [worker-local A100 follow-up](private-hardware.md) kept
Dynamo and both private host caches enabled. It confirmed a local
restore after GPU eviction. Adaptive hints reduced wasted preparation
under pressure but showed no repeatable speedup over hints off.

## What happens when a client starts typing?

1. The client sends an expiring reference to a previously authorized
   prefix. It keeps the text being typed on the device.
2. The gateway checks scope, model revision, prefix identity and budget.
   Duplicate or stale hints can be dropped. A worker with the prefix
   already resident on its GPU needs no preparation.
3. For an admitted hint, prepare the known prefix on a candidate worker.
   The first experiment uses a one-token request so the same action can
   run with LMCache enabled or disabled. Discard its output and account
   for the extra work. A worker may restore its own host copy or compute
   missing blocks locally. A generic prefetch acknowledgement does not
   prove that the GPU has the blocks.
4. Route the actual prompt independently at submission. Recheck prefix
   compatibility and worker load. A missing, late or incorrect hint must
   leave normal inference available.

An authorized public prefix can serve multiple clients on the **same**
worker. If A is busy, B can use its own copy or recompute from an
authorized prefix. A copy held only by A cannot supply B. Private
sessions must remain isolated even when token sequences match.

## Planned serving comparisons

Keep both vLLM workers, GPU memory limits, model, input schedules,
pressure bursts and measurement method fixed. The following eight
configurations all enable GPU prefix caching. Each row has a matched
pair with the same router and host cache.

| Routing | Per-worker LMCache | Hints off | Hints on |
| --- | --- | --- | --- |
| Direct vLLM | Off | `local` | `local-hints` |
| Dynamo KV-aware | Off | `local-dynamo` | `without-lmcache` |
| Direct vLLM | On | `local-lmcache` | `without-dynamo` |
| Dynamo KV-aware | On | `without-hints` | **`kvcue`** |

The ninth control, `no-reuse`, also disables vLLM prefix caching between
requests. Compare it with `local` to isolate the GPU prefix cache.
Attention still uses KV within each generation. Compare full KVCue with
each `without-*` row to measure the incremental effects of hints,
LMCache and Dynamo.

The initial plan uses direct vLLM dispatch to the worker with the fewest
outstanding requests, rotating ties, when Dynamo is disabled. This
comparison includes frontend overhead as well as routing decisions.
LMCache receives a private 2 GiB host budget per worker when enabled.
The worker layout, one-token warm-up and direct dispatch policy are
experimental choices. Keep one hint admission policy across paired runs.

### Checks for the wider comparison

- Prime A. An unseen prefix on B must miss even when A retained it.
  Verify zero remote reads and separate cache configurations.
- Prove local host reuse by evicting a known prefix from GPU memory while
  retaining it locally in LMCache. Verify a restore to the same worker,
  then repeat with LMCache disabled and with a different private scope.
- Include a memory-pressure case. If everything fits on the GPU, the
  host tier may have no useful work. Report host restores separately
  from local GPU hits, recomputation and failed preparation.
- Compare p50, p95 and p99 TTFT from submission, unhinted p95, completion
  counts, queue depth, goodput and total prefill including speculative
  work. Account for abandoned warm-ups and check whether final demand
  chose the prepared worker.

Generate the [offline plan](../../scripts/plan_local_serving.py) with
`make local-serving-plan`. It writes `runs/local-serving-plan/study.json`
and six input schedules, covering two scenarios and seeds 67–69. The
54 combinations are planned runs. The earlier `make serving-study`
launcher reproduces the shared-cache study and cannot execute this plan.

## Measured local-only simulation

[Milestone 3](../simulation/client-hints.md#controlled-experiments) tested local
warm-ups with ordinary load balancing. The new experiment holds
**cache-aware routing** fixed. The embedded llm-d router in BLIS scores
load, queue depth and local prefix coverage. This is a simulation with
no Dynamo service, LMCache or shared storage.

| Targeted follow-up TTFT | Hints off | Hints on | All-demand p95 change |
| --- | ---: | ---: | ---: |
| Two clients, each follow-up | 35.064 ms | 35.064 ms | 0 ms |
| Busy owner | 47.609 ms | 35.064 ms | 0 ms |

The busy-owner hint computed 257 prompt tokens early and saved
12.545 ms on the targeted follow-up. The two-client router already
found both prefixes without an early request.

For sustained traffic each pair replayed the same 1,000 requests from
eight clients, on two simulated workers. Each latency is the mean of
the corresponding per-seed percentile for seeds 42–46. The unhinted
demand schedule is identical at both lead times.

| Client notice | p95 off | p95 on | p99 off | p99 on | Warm-ups with later local match / dispatched |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 89.373 ms | 90.266 ms | 100.611 ms | 103.074 ms | 1,892 / 2,084 |
| 200 ms | 89.373 ms | 90.530 ms | 100.611 ms | 102.003 ms | 963 / 1,119 |

At 100 ms, demand prefill fell by 258,736 tokens across five seeds,
while warm-ups computed 260,590. At 200 ms, demand prefill fell by
126,512 and warm-ups computed 140,639. The extra computation erased
the aggregate token savings in both cases. A local match alone does
not establish a latency benefit. Test selective admission under queue
pressure before considering automatic warming for every hint.

Run `make local-hints` after `make setup-blis`. The [runbook](../runbook.md)
explains how to inspect the paired results.

The [follow-up load study](../simulation/local-load.md) varied the arrival rate and
added background work. With 100 ms of notice and uneven pressure at
a 280 ms mean arrival gap, foreground p95 fell from 61.47 to 53.57 ms.
At a 70 ms gap both workers were nearly saturated and p95 rose from
72.89 to 77.73 ms. These are averages over ten new simulation seeds.
The [hardware test](private-hardware.md) evaluated admission based on
spare capacity under two burst patterns.
