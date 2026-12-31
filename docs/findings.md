# Why more cache hits did not reliably shorten the wait

**The hypothesis.** If the client signals which conversation is about to
resume, a worker can prepare its key–value (KV) cache while the user
types. Moving that work earlier should reduce the time from submitting
the prompt to receiving the first token (TTFT).

**The result.** We could prepare KV early and improve hit rates. We did
not find a repeatable reduction in p95 TTFT over a strong hint-free
alternative under load. A separate [eviction experiment](#4-what-if-a-long-history-was-evicted)
found a large benefit for individual follow-ups on idle GPUs.

Three load experiments used two A100 40 GB GPUs, Qwen3-0.6B, vLLM, Dynamo
and, where specified, LMCache. The [58 trial summaries](data/a100.csv)
cover 7,104 foreground requests across repeated conditions. Each p95
below averages per-run 95th percentiles. Compare policies **within**
each experiment. The workloads and what a hint could trigger changed
between experiments.

## 1. Could a client get ahead of a shared-cache read?

The first study let one client reuse a public prefix from another
client or let an alternate worker fetch it when the owner was busy.
A hint asked LMCache to prepare a host copy. All policies used Dynamo.

| Mean p95 TTFT | Local GPU only | Shared on demand | Server prediction | Client hint |
| --- | ---: | ---: | ---: | ---: |
| Cross-client reuse | **73.23 ms** | 108.54 ms | 114.53 ms | 117.19 ms |
| Busy prefix owner | **83.10 ms** | 194.60 ms | 203.90 ms | 183.10 ms |

The busy-owner result is a real exception. Hints beat shared retrieval
by **5.9% in aggregate** and improved p95 on all three seeds. In the
cross-client case they raised p95 by 8.0%. Shared retrieval already
gave all 480 requests in each scenario a full prefix hit. Hints could
only change *when* work happened. The local GPU baseline had some
misses and still won both comparisons. The small set of recurring
prefixes fit in GPU memory. We cannot assign the entire difference to
connector overhead. [Shared-cache measurements](serving/shared-hardware.md)

## 2. Could preparing a private copy help?

We removed shared storage. Worker A owned each prefix. A hint could
send a one-token request to worker B to prepare the prefix there.
Dynamo chose where the real request ran. Each policy saw 288 requests
across three seeds under uneven pressure.

| Preparation | Full hits | p95 TTFT | Within 150 ms | Uncached prompt tokens |
| --- | ---: | ---: | ---: | ---: |
| Off | 219 | **982.81 ms** | 265 | 82,944 |
| Every eligible hint | 284 | 1,412.07 ms | 255 | 86,265 |
| Adaptive admission | 235 | 1,026.71 ms | 265 | 86,085 |

Three things limited the value of warming.

- **Redundant work.** Of 249 unconditional warm-ups, 181 already found
  the whole prefix in cache. Speculation saved some prompt computation
  at submission, but total uncached prompt tokens rose 4.0% after
  counting preparation and background work.
- **Timing and placement.** Of those 249 warm-ups, 190 finished before
  submission. Only 126 also matched a full hit on B. A match does not
  tell us whether the same request would have hit anyway. The five
  slowest requests in every run went to A.
- **Contention.** With pressure on both workers, zero of 249 warm-ups
  finished before demand arrived. Total prefill rose 24.8%. Adaptive
  admission skipped all 249. With no warm-ups left, small timing
  differences from the off condition cannot demonstrate a prefetch gain.

Adaptive admission limited the penalty under uneven load. Its p95
changes were −312, +255 and +189 ms across the three seeds. An isolated
eviction probe verified a restore from A's private host cache, but the
timed trials recorded **zero host restores**.
[Worker-local measurements](serving/private-hardware.md)

## 3. Did advance notice improve scheduling?

We separated three decisions. The reactive scheduler picked a worker
at submission using unfinished job counts and estimated prefix locality.
Advance scheduling added a tentative choice 100 ms earlier, rechecked
on arrival. Selective preparation also allowed a one-token warm-up.
The Dynamo baseline made its own placement decisions.

| One busy worker | Requests on A / B | Full hits | Mean TTFT | Mean p95 | Within 150 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamo KV | 66 / 222 | 219 | 184.20 ms | 1,183.44 ms | 265 / 288 |
| Reactive, no hint | 0 / 288 | 216 | **91.08 ms** | **106.77 ms** | 288 / 288 |
| Advance scheduling | 0 / 288 | 216 | 91.62 ms | 108.07 ms | 288 / 288 |
| Plus selective preparation | 0 / 288 | 258 | 92.90 ms | 110.99 ms | 288 / 288 |

Advance notice changed **zero** destinations relative to reactive routing.
Selective preparation added 42 hits, all on the first pass through the
prefixes. Only 15 of the 42 warm-ups finished before submission. For the
remaining three passes, reactive routing already hit on 216 of 216
requests. There was no further prefix miss to prevent.

### What drove the routing result?

All 23 Dynamo requests that exceeded 150 ms ran on A and had full
prefix hits. In each seed, five of the first 24 requests went to A.
Those were the five slowest requests in the entire run. With 96 requests,
the fifth slowest sets nearest-rank p95. That explains why the change
in p95 was so much larger than the change in the fraction meeting the
150 ms target.

As a **post hoc diagnostic**, excluding the first pass brings mean p95
to 117.97 ms for Dynamo and 103.16 ms for reactive routing. That narrows
the difference from 91.0% to 12.6%. The full-run numbers above remain
the primary comparison.

The gateway observed every unfinished job, even the synthetic background
requests. All 288 reactive choices agreed with picking the less busy
worker. In a separate CPU model, that simple rule tied reactive p95 on
all 40 additional schedules. We did not independently test that rule on
hardware or tune Dynamo. With both workers busy, the single hardware
check gave 1,788.68 ms for reactive routing and 1,779.95 ms for Dynamo.
[Scheduling controls and limitations](serving/intent-scheduling.md)

## 4. What if a long history was evicted?

In a separate experiment, both A100 workers first saw the same synthetic
7,680-token history. Unrelated requests displaced it. Once the workers
were idle, one received a one-token warm-up using the history and a
dummy token. Both received the same 16-token follow-up at a fixed deadline.
We alternated the hinted worker and included launch lag in the wait.

| State and notice | Pairs | Mean wait without hint | With hint |
| --- | ---: | ---: | ---: |
| Evicted, 1 s | 2 | 182.04 ms | 74.08 ms |
| Evicted, 3 s | 2 | 192.23 ms | 74.42 ms |
| Evicted, 10 s | 2 | 198.17 ms | 77.55 ms |
| Already resident, 1 s | 2 | 80.14 ms | 75.92 ms |

Across all six evicted pairs, wait fell **60.5%**, from 190.81 to
75.35 ms. The unhinted request and the warm-up both missed on GPU
and host. Preparation finished in 177–187 ms, so even one second gave
enough time. Each hinted demand then hit all 7,680 tokens on GPU.
This moved computation earlier and required an extra generation request.
The two resident controls show only a small difference. Two additional
host-restore probes recovered 2,048 / 2,048 and 2,048 / 0 tokens across
the paired workers. Neither established a full LMCache restore.

The [local BLIS replay](../scripts/study_long_history.py) modeled Llama
3.1 70B on four H200s. A single evicted follow-up fell from 571.020
to 32.888 ms at each lead. A resident follow-up stayed at 32.888 ms.
The hardware used Qwen3-0.6B with private LMCache pools. These probes
assume a correct hint and an idle worker. They do not measure throughput,
false-hint cost or sustained p95. [Reproduction steps](runbook.md#long-history-probe)

## Why the LLM-Prefetch result can coexist with ours

[Shu Wang’s LLM-Prefetch](https://ieeexplore.ieee.org/abstract/document/11477382/keywords)
reports **36% lower TTFT**. The mechanism depends on two intervals.
During a long pause, another request can displace an old conversation
from GPU memory. Once the user starts typing, the server can use idle
capacity to prepare that history before submission. This can take
expensive work out of the user's wait.

The [paper’s third reference](https://api.crossref.org/works/10.1109/ISCAIT69154.2026.11477382)
helps explain the first interval. In a separate [production trace study](https://www.usenix.org/system/files/atc25-wang-jiahao.pdf#page=7),
80% of KV reuses occurred within ten minutes for consumer traffic and
within ten seconds for API traffic. These are reuse intervals. The
[public traces](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)
record arrivals but do not reveal when typing began.

KVCue’s [controlled BLIS follow-ups](simulation/client-hints.md#controlled-experiments)
also benefited from local preparation, dropping from 47.609 to 35.064 ms.
Our scheduling test instead repeated 24 prefixes with 100 ms notice.
Even mean TTFT showed no advantage from adding hints to reactive routing.
When the prefix already hits, there is no missing history to prepare.

**Evidence limit.** The public abstract and bibliographic records leave
the exact baseline, latency statistic, model, typing interval and eviction
rate unverified. We have no basis for treating 36% as a p95 target.
Our eviction probe isolates one mechanism. It leaves the frequency of
these favorable conditions in real traffic open.

## What the simulations and component checks established

| Question | Observation |
| --- | --- |
| Can a transfer save compute and still be slower? | [BLIS](simulation/ttft-analysis.md) showed most additional wait before the first scheduled batch. More reuse did not compensate for those delays. |
| Can an early read help? | A [controlled transfer](simulation/transfers.md) cut one follow-up from 44.444 to 37.064 ms. With [1 GiB shared capacity](simulation/capacity.md), direct reads cut p95 from 154.971 to 143.432 ms. Local routing reached 89.373 ms. |
| Do prefix length and traffic matter? | With [longer prefixes and lighter traffic](simulation/prefixes.md), prefetch improved mean latency much more than p95. [Filtering duplicate writes](simulation/policies.md) reduced write volume by 63.1% in one configuration. |
| Can local warming help under load? | Across [ten fresh BLIS seeds](simulation/local-load.md), uneven pressure with spare capacity lowered p95 by 12.85% at 7.6% more prefill. Near saturation the same policy raised p95 on every seed. |
| Did the components work? | [CPU tensor checks](serving/cpu-transport.md) and [LMCache controls](serving/cpu-cache.md) verified reuse and isolation. [Mocker](serving/mocker.md) and [DynoSim](serving/dynosim.md) tested routing with simulated workers. |

These are short synthetic workloads on one physical host. Most hardware
conditions used three seeds. With 96 requests, p99 is the slowest request,
and p95 of the 13 deliberately unhinted requests is also a maximum. We
cannot infer a production speedup, a cost saving or a general failure of
client hints. The tested implementation does not justify enabling
speculation by default.

[Reproduction guide and metric definitions](runbook.md)
