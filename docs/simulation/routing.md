# Milestone 4 · Cache-aware routing

**On the eight-client workload, routing alone gave the lowest p95 time to
first token (TTFT) of the shared-cache policies tested.** Early hints still
helped a client bypass a busy worker in a controlled example. The two
outcomes answer different questions. One measures the wait for a particular
follow-up. The other includes the effect of extra work on all clients.

[Run the experiment and inspect a decision](shared-experiments.md#9-compare-routing-policies)
or read the [study script](../../scripts/study_routing.py). All times below
come from BLIS v0.26.3 on its simulated clock.

## What the router knows

The embedded llm-d router filters workers, then selects the highest
[weighted score](https://github.com/inference-sim/llm-d-router/blob/v1.1.0-blis.1/pkg/epp/scheduling/scheduler_profile.go#L256-L281).
The same policy runs separately for each admitted warm-up and each demand.
A previous placement never forces the next one.

| Policy | Active | Queue | Prefix | Question |
| --- | ---: | ---: | ---: | --- |
| `load-only` | 1 | — | — | How does the original load balancer perform? |
| `load-queue` | 3 | 1 | 0 | How much does sampled queue depth contribute? |
| `cache-aware` | 3 | 1 | 2 | Can a local hit save work without overloading one replica? |
| `locality-first` | 3 | 1 | 6 | When does a strong preference for local reuse hurt? |

- [Active](https://github.com/inference-sim/llm-d-router/blob/v1.1.0-blis.1/pkg/epp/framework/plugins/scheduling/scorer/activerequest/active_request.go#L179-L202)
  favors fewer in-flight requests. Idle workers score 1. Busy workers
  score 1 minus their count divided by the largest eligible count.
- [Queue](https://github.com/inference-sim/llm-d-router/blob/v1.1.0-blis.1/pkg/epp/framework/plugins/scheduling/scorer/queuedepth/queue.go#L85-L116)
  uses the most recent waiting queue sample. The shortest scores 1 and
  the longest 0, with linear interpolation. Equal queues score 1. Workers
  without a sample receive no queue contribution.
- [Prefix](https://github.com/inference-sim/llm-d-router/blob/v1.1.0-blis.1/pkg/epp/framework/plugins/scheduling/scorer/prefix/plugin.go#L135-L173)
  measures the fraction of complete prompt blocks matched in the local GPU
  index. [Engine events](https://github.com/inference-sim/inference-sim/blob/v0.26.3/sim/llmd/kvevents.go#L15-L60)
  update the index. Speculative indexing is disabled. A delayed update can
  hide a match or leave stale information. Workers check actual reuse after
  routing and can fetch or recompute missing blocks.

The [weights](../../src/kvcue/adapters/blis_routing.py) are heuristics. With
equal queue scores, a three-point advantage for an idle worker over the
busiest one outweighs a two-point local match. At equal load, locality
breaks the tie. The diagnostic raises the maximum prefix bonus to six.
Shared directory presence, free memory and transfer time have no direct
score. Storage and worker limits still apply during execution.

## Three decisions to inspect

**Two public prefixes.** In [multi-client](../../configs/traces/multi-client.json),
each follow-up uses a prefix published by the other client. Without hints,
load-only and load-queue each read 80 MiB from shared storage. Cache-aware
routing sends both clients to workers that already have their blocks.
Shared reads fall to zero and both follow-ups drop from 46.436 to 37.064 ms.
Adding hints leaves those times unchanged.

**One busy source.** In [busy-worker](../../configs/traces/busy-worker.json),
worker 0 holds a private 256-token prefix and has 12 requests in flight.
Worker 1 is idle. Demand ID 25 has 18 blocks, of which 16 are cached.
Without hints the scores are

| Worker | Active | Queue | Prefix | Cache-aware total | Locality-first total |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 16/18 | 1.778 | 5.333 |
| 1 | 1 | 1 | 0 | 4.000 | 4.000 |

Locality-first sends demand to worker 0 and takes **925.063 ms**. Both
cache-aware and load-only send it to worker 1, which retrieves 40 MiB and
takes **44.444 ms**. With an early hint, worker 1 can fetch before demand
and the follow-up takes **37.064 ms** under either policy. All-demand p95
remains 1,284.906 ms because the background burst dominates the tail.

**Three clients want the same prefix.** In [hot-prefix](../../configs/traces/hot-prefix.json),
alpha publishes a public prefix. Beta, gamma and delta send overlapping
hints. The gateway dispatches one warm-up and suppresses two duplicates.
Their final requests arrive 5 ms apart. With hints, cache-aware routing
chooses workers 0, 1, 0 and takes 37.064, 44.444 and 69.871 ms.
Locality-first keeps all three on worker 0 and takes 37.064, 76.448 and
71.448 ms. It saves a 40 MiB read at the cost of a longer wait.

## Sustained traffic

The study keeps [worker and storage budgets](shared-cache.md) and
[gateway limits](client-hints.md#replay-contract) fixed. Each seed from
42 through 46 supplies 1,000 demand requests across eight clients and two
workers. For each lead time the three main policies run on the same trace
with hints off and on. Locality-first is confined to the small probes.
All demand completed across 24 controlled and 60 sustained replays with
zero demand preemptions. No-hint demand results repeat across lead times,
so there are five independent seeds.

Each entry below is the range of paired p95 changes across seeds, measured
from final submission. Negative values mean a shorter wait. B uses shared
storage and load-only routing with hints off. D adds both cache-aware
routing and client hints.

| Change | 100 ms notice | 200 ms notice |
| --- | ---: | ---: |
| B → cache-aware, hints off | −46.347 to −40.047 ms | −46.347 to −40.047 ms |
| Load-queue → cache-aware, hints off | −46.299 to −37.744 ms | −46.299 to −37.744 ms |
| Load-only with hints → D | −50.859 to −46.039 ms | −56.128 to −41.061 ms |
| B → D | −43.220 to −38.181 ms | −39.407 to −33.988 ms |
| Cache-aware without hints → D | **+0.414 to +5.421 ms** | **+4.227 to +10.923 ms** |

The first row is a **26.8–30.1%** reduction. The second isolates the
prefix weight while keeping queue scoring enabled. Across the five seeds
without hints, shared reads fell from 14,565 MiB in B to 4,557.5 MiB
with cache-aware routing.

At 100 ms, switching from load-only with hints to D increased completed
warm-ups followed by full local reuse from 939 to 1,647. Warm-ups that
finished on a different worker from demand fell from 551 to 183. A local
match can include blocks already present before preparation. To measure
the incremental effect of hints, use the last row. For example, seed 42
went from 154.118 ms in B to 107.771 ms with routing alone and 113.192 ms
in D.

These are observed ranges for one synthetic traffic model. A warm-up is
a one-token generation that can read, compute and write KV. A dedicated
transfer service could impose different costs. Establishing where hints
pay off requires varying load, reuse and resource limits. This simulation did not measure hardware latency
or serving cost. The [follow-up study](transfers.md)
compares this warm-up with dedicated reads and adaptive admission.
