# Milestone 5 · When do client hints help?

**Shared KV delivered most of the p95 improvement.** Accurate hints still
helped some requests substantially. At 1,024 tokens and lighter traffic,
they cut average time to first token (TTFT) by **18.5%** and p99 by
**6.7%**. The p95 gain was only **0.13 ms**. Shared reads grew by 22%
and writes by 167%. For this workload, the research question is whether
we can keep the latency benefit with less traffic.

[Reproduce the studies](runbook.md#12-test-prefix-length-and-client-signals)
or inspect the [workload generator](../src/kvcue/experiments/prefix_workload.py),
[experiment plan](../src/kvcue/experiments/prefix_study.py) and
[paired analysis](../src/kvcue/experiments/prefix_report.py). All numbers
come from BLIS simulations of synthetic requests.

## Follow-up on ten fresh seeds

We selected two cases from the first sweep. At 512 tokens and the
original arrival rate, Direct beat both routing controls on four of five
seeds. At 1,024 tokens and one sixth the rate, it beat both on all five.
We repeated each case with seeds 47–56. The two cases differ in both
length and load. Compare policies **within** a case.

Each row averages ten replays of 400 requests. Latencies are milliseconds
from submission of the final prompt. Each percentile is computed within
a replay and then averaged over seeds. Traffic is the mean MiB per replay
for all shared jobs, including speculative reads and duplicate transfers.

| Tokens and spacing | Policy | Mean TTFT | p95 | p99 | Read MiB | Write MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512 · 1× | Local | 164.902 | 298.589 | 356.088 | 0 | 0 |
| 512 · 1× | Shared | 140.890 | 225.674 | 280.418 | 17,405 | 8,418 |
| 512 · 1× | Direct | 137.224 | 222.963 | 283.324 | 23,375 | 10,074 |
| 512 · 1× | Adaptive | 140.250 | 224.523 | 278.266 | 18,176 | 8,863 |
| 512 · 1× | Server | 142.141 | 225.040 | 280.597 | 23,294 | 8,561 |
| 512 · 1× | Cost | 137.162 | 223.651 | 278.945 | 23,387 | 9,884 |
| 1,024 · 6× | Local | 96.026 | 119.201 | 126.040 | 0 | 0 |
| 1,024 · 6× | Shared | 74.165 | 106.847 | 133.043 | 38,890 | 18,678 |
| 1,024 · 6× | Direct | 60.450 | 106.718 | 124.192 | 47,494 | 49,893 |
| 1,024 · 6× | Adaptive | 61.113 | 106.728 | 124.724 | 45,955 | 47,752 |
| 1,024 · 6× | Server | 73.928 | 106.875 | 131.308 | 70,666 | 21,463 |
| 1,024 · 6× | Cost | 60.450 | 106.718 | 124.192 | 47,494 | 49,893 |

**512 tokens.** Enabling shared storage cut mean p95 by 72.92 ms. Adding
Direct saved a further 2.71 ms on average, with changes ranging from
22.18 ms faster to 8.32 ms slower. Direct beat Local on 9/10 seeds,
Shared on 6/10 and Server on 4/10, with one tie against Server. P99 got
worse on average. Direct used 34% more read traffic than Shared while
reducing uncached prompt tokens by just 0.1%. Adaptive limited the
increase in reads to 4.4% and had the lowest mean p99 here.

**1,024 tokens.** Direct reduced mean TTFT on all ten seeds compared with
both Shared and Server. Against Shared, p95 improved on nine seeds and
tied on one. P99 improved on eight and tied on two. Mean time before the
first scheduled batch fell from 36.87 to 23.08 ms. This accounts for
almost the entire 13.71 ms mean TTFT improvement. Uncached prompt tokens
fell by only 0.64%. These results are consistent with moving KV reads
earlier, with little change in how much prompt work the workers avoid.

### Why did write traffic grow?

At 1,024 tokens, Direct spent **63% of its write traffic on duplicates**.
The [storage bridge](../src/kvcue/adapters/blis_storage.py) charges for a
scheduled transfer before the directory checks which blocks are already
present. The storage logs confirm that every scheduled write block was
accepted in both follow-ups. For these runs we can subtract newly
published bytes from scheduled bytes to measure duplicate traffic.

| 1,024 tokens · 6× | Scheduled MiB | Newly published MiB | Duplicate MiB |
| --- | ---: | ---: | ---: |
| Shared | 18,677.50 | 18,471.75 | 205.75 |
| Direct | 49,892.75 | 18,406.00 | 31,486.75 |

These are per-replay means. A block reinserted after eviction counts
as newly published. At 512 tokens, both policies published 7,569.5 MiB
while duplicate traffic rose from 848 to 2,504 MiB with Direct. Check
whether the directory could have identified duplicates **before**
scheduling. Some blocks may have arrived from another transfer in the
meantime. The avoidable fraction remains unknown.

### Did the two intended uses of shared KV occur?

A **match** means the read installed KV, the request went to the prepared
worker and that worker reused the full prefix locally. A **new match**
means the corresponding Shared request lacked a full local hit. It could
still have retrieved the prefix on demand. Counts below are totals over
ten seeds for Direct.

| Case | Reads started | Matches | New matches | Used KV from another client | Moved to a shorter queue |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 · 1× | 935 | 237 | 189 | 96 | 15 |
| 1,024 · 6× | 2,451 | 1,967 | 1,849 | 981 | 3 |

The last two columns can overlap. The queue check requires that the
worker serving the hint's source request still held the full prefix and
had more waiting requests than the target at dispatch. Cross-client reuse
was common in the lighter case. Queue relief was rare. The
[busy-worker experiment](transfers.md#controlled-results) isolates that
second mechanism more directly. A match alone cannot establish how much
time the request saved.

## Prefix length and traffic

The initial sweep used seeds 42–46. The mixed workload has eight
explicitly public prefix groups and eight groups scoped separately to
each client. At 1×, requests arrive 10–40 ms apart, about 40 requests
per second. At 6× the gaps are six times longer. Cells give mean
per-seed p95 TTFT in milliseconds. Lower values are better.

| Spacing | Tokens | Local | Shared | Direct | Adaptive | Server | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1× | 256 | 89.996 | 168.301 | 160.525 | 163.459 | 166.244 | 160.525 |
| 1× | 512 | 290.187 | 234.337 | 228.803 | 229.618 | 232.869 | 226.873 |
| 1× | 1,024 | 10,300.708 | 8,067.044 | 8,019.872 | 8,067.044 | 8,185.985 | 8,165.466 |
| 1× | 2,048 | 37,210.372 | 35,357.661 | 35,357.661 | 35,357.661 | 35,357.661 | 35,357.661 |
| 6× | 256 | 49.099 | 50.811 | 50.771 | 50.811 | 50.821 | 50.771 |
| 6× | 512 | 61.887 | 63.527 | 63.473 | 63.487 | 63.627 | 63.473 |
| 6× | 1,024 | 119.323 | 107.383 | 106.769 | 106.799 | 106.991 | 106.769 |
| 6× | 2,048 | 391.207 | 248.953 | 249.722 | 248.953 | 255.027 | 249.179 |

Local won at 256 tokens at both arrival rates. The crossover depended
on load. At 512 tokens, Shared beat Local at 1× but lost at 6×.

**The two longest prefixes at 1× overloaded the workers.** For example,
at 2,048 tokens the mean wait for the first scheduled batch with Shared
rose from 4.69 seconds in the first quarter to 32.52 seconds in the last.
Direct found all missing blocks available 377 times across the five seeds.
Every one of those reads failed the worker capacity check. The equal
latencies reflect zero advance reads. These finite bursts give no
estimate of sustainable throughput.

## Sharing and signal quality

This sweep held length at 2,048 tokens and spacing at 6× on seeds 42–46.
The first four profiles change reuse opportunities. The last four change
only client signals on the same mixed demand. Times are mean per-seed
p95 TTFT in ms. Wins count seeds where Direct was faster than Shared.

| Profile | Change from mixed | Shared | Direct | Server | Cost | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `mixed` | Correct hints 100 ms early when possible | 248.953 | 249.722 | 255.027 | 249.179 | 2/5 |
| `private` | All 16 groups scoped to the requesting client | 349.419 | 345.281 | 346.795 | 345.281 | 4/5 |
| `public` | All 16 groups shareable across clients | 152.441 | 175.185 | 163.471 | 174.902 | 0/5 |
| `sticky` | 75% chance to repeat the client's last group, otherwise draw normally | 176.612 | 176.715 | 177.405 | 176.705 | 1/5 |
| `jitter` | Draw lead uniformly from 25, 50, 100, 200 or 400 ms | 248.953 | 251.863 | 255.027 | 251.042 | 2/5 |
| `wrong` | 25% chance to name another known prefix in the same scope if available | 248.953 | 253.771 | 255.027 | 250.448 | 1/5 |
| `abandon` | Add one independent hint per four offers, cancel after 60 ms without demand | 248.953 | 250.357 | 255.027 | 249.814 | 1/5 |
| `combined` | Apply jitter, mistakes and abandoned turns together | 248.953 | 252.593 | 255.027 | 248.248 | 2/5 |

In the public case, 824 of 940 Direct matches used KV from another
client. The mean TTFT fell from 90.81 to 71.86 ms, yet p95 rose by
22.74 ms and worsened on all five seeds. Sharing reduced the number of
distinct prefixes in the working set. Its effect on shared storage
alone was substantial. Even good advance information can increase
traffic and hurt the slowest requests.

Adaptive started no reads in this sweep and equalled Shared. A fresh
2,048-token read plus another prefix of reserved space exceeds a
worker's 3,248-token capacity. In the combined case, Direct saw 411
extra cancellation signals, with 77 transfers classified as cancelled.
It read 93,953 MiB per replay against 60,056 MiB for Shared.

## What the six policies measure

Every policy uses the same [cache-aware router](routing.md) at submission.
Comparing Shared with Direct isolates the incremental effect of advance
reads. Comparing Local with Shared measures the effect of adding the
shared storage path and host cache.

| Policy | What happens before submission |
| --- | --- |
| Local | No hints. Each worker relies on its own KV. |
| Shared | No hints. Workers can retrieve shared KV on demand. |
| Direct | A client identifies an earlier compatible request. [D2](transfers.md) reads missing blocks if they are available and fit the target. |
| Adaptive | [D3](transfers.md#additional-checks-in-d3) also checks queues, headroom, nearby copies, link occupancy and expected lead time. |
| Server | Use D2 with a prediction based on past requests, without client signals. |
| Cost | Use D2 only when the estimated read fits the expected lead time and costs less time than the estimated prefill it could avoid. |

**Signals.** A client can refer only to a compatible prefix submitted
before the hint. The clean profile assumes the client knows its next
prefix and submission time. The server predicts the same client's last
prefix after observing at least two arrivals. It averages the latest
gap and its previous estimate with equal weights, then schedules a
forecast 100 ms before the predicted return. An earlier arrival
supersedes a pending forecast. Both paths use the same gateway limits
but can issue different numbers and sizes of reads. Server is a simple
history-based control. The experiment leaves open how a stronger
predictor would perform with an equal budget for speculative bytes.

**Time estimate.** Each prefix length gets a separate cold and warm
calibration on one idle worker. The two requests arrive two seconds
apart with 32 suffix tokens and eight output tokens. Subtract warm TTFT
from cold TTFT and divide by the number of prefix blocks. Rounding down
gave 784, 786, 1,063 and 1,073 microseconds per block in increasing
length order. The [admission rule](../src/kvcue/gateway/admission.py)
multiplies idle read time by one plus the number of competing transfers
on the busiest link. It skips reads estimated to take at least 99 ms
after dispatch or at least the estimated prefill time for missing blocks.
The expected notice stays fixed even during jitter. In the 512-token
follow-up, 28 decisions skipped a read on prefill cost grounds. At 1,024
tokens in the follow-up, Cost and Direct made the same decisions.
This rule only governs speculation. Normal demand can still fetch KV.

## Scope and next test

- Each replay starts cold with eight round-robin clients, two workers,
  16-token blocks and 128 MiB of KV per device. Shared policies use
  8 GiB of shared storage with `nvme_gen4` timing. Suffixes are 16–64
  tokens and outputs are four, eight or 16 tokens.
- To fit long prefixes the study uses a 2,304-token model window, 512 MiB
  of host cache per worker with shared storage, and a 4,096-token gateway
  budget. The ordinary commands retain their defaults. The gateway holds
  one reservation per client, two total. Hints expire after 500 ms and
  dispatch takes 1 ms. The batch limit remains 1,024 tokens.
- The [version 2 transfer extension](transfers.md#how-a-dedicated-read-works)
  preserves KV event ordering during concurrent installation. The direct
  path models shared reads and block installation. Real RPC overhead,
  host staging and GPU overlap need hardware validation.
- All 600 replays completed 400 requests each. The two sweeps share 30
  identical mixed replays. The simulator reuses demand across policies
  and signal variants by design. The number of independent seeds is
  small, and a 400-request p99 depends on a handful of observations.
  Treat these as workload-specific results. Serving cost is unmeasured.

**Next test.** Check membership before scheduling shared writes, and
measure how many duplicate transfers this prevents. Compare Direct and
Server under the same speculative byte budget with this check both on
and off. Track queueing and the latency of requests without hints as
well. Then test a demand-time choice between retrieval and recomputation.
