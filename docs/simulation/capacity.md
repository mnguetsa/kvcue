# Milestone 5 · Shared KV capacity

**Advance reads helped once the shared store had room for more prefixes.**
At 1 GiB, direct reads reduced mean p95 time to first token (TTFT) from
154.971 to 143.432 ms compared with the same cache and router with hints
off. All five seeds improved. The fastest policy overall was still
**local KV with cache-aware routing at 89.373 ms**.

[Reproduce the study](parameter-sweeps.md#11-sweep-shared-cache-capacity) or inspect
the [experiment plan](../../src/kvcue/experiments/capacity.py) and
[analysis](../../src/kvcue/experiments/capacity_report.py). These are BLIS
simulations on synthetic demand. The hardware studies used different workloads and capacities.

**Simulator version.** These tables record the original transfer extension.
After the [event-ordering fix](transfers.md#how-a-dedicated-read-works),
49 of the 50 D2 and D3 replays reproduced the same demand rows. In the
8 GiB D3 replay for seed 46, p95 rose by 0.295 ms. The new five-seed D3
mean at that size is 165.163 ms with 20,539 MiB of reads per replay.
All D2 comparisons below reproduced unchanged.

## What changes when hints arrive early?

Each cell is the mean of five per-seed p95 TTFTs in milliseconds.
Compare across a row to isolate a policy change at a fixed storage
budget. Read down a column to see the effect of capacity on one policy.

| Shared budget | B | B + hints | B + routing | D1 warm-up | D2 direct | D3 adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 MiB | 153.679 | 161.758 | 110.775 | 113.184 | 110.944 | 110.911 |
| 1 GiB | 173.288 | 175.324 | 154.971 | 143.006 | 143.432 | 145.135 |
| 2 GiB | 178.548 | 186.520 | 168.833 | 168.013 | 162.604 | 165.575 |
| 4 GiB | 174.328 | 180.368 | 169.831 | 170.902 | 163.857 | 166.378 |
| 8 GiB | 171.435 | 177.976 | 166.786 | 169.027 | 161.279 | 165.104 |

B uses load balancing and on-demand shared reads. B + hints adds a
one-token warm-up. B + routing uses cache-aware routing without hints.
[D1–D3](transfers.md) keep that router and change how hints prepare KV.
The local controls use no shared storage. A scored 89.995 ms with load
balancing, A + routing scored 89.373 ms and C scored 94.986 ms with local
warm-ups and load balancing.

### How consistent was the gain?

For each seed, subtract B + routing p95 from D2 p95 at the same capacity.
Negative values mean faster demand. The ranges show the observed spread
over five traces. Five seeds give limited evidence about other workloads.

| Shared budget | Mean paired change | Across seeds | Faster seeds |
| --- | ---: | ---: | ---: |
| 512 MiB | +0.169 ms | −1.693 to +1.714 ms | 1/5 |
| 1 GiB | −11.539 ms | −26.333 to −2.475 ms | 5/5 |
| 2 GiB | −6.228 ms | −10.635 to −2.593 ms | 5/5 |
| 4 GiB | −5.974 ms | −8.351 to −0.608 ms | 5/5 |
| 8 GiB | −5.507 ms | −7.800 to −4.380 ms | 5/5 |

At 1 GiB, D1 also improved on all seeds. It averaged 37,025 computed
prompt tokens in completed warm-ups per replay. D2 needed no speculative
inference. At 8 GiB, D3 used 59.5% fewer speculative read bytes than D2
but gave up 3.825 ms of mean p95. Total reads fell from 21,986 to
20,600.5 MiB per replay because demand can still fetch skipped blocks.

## Did shared storage make the hinted prefix available?

Across the five traces, clients sent 4,633 signals. At every size the
gateway reserved 2,084. The table follows D2 reservations whose selected
worker lacked at least one block. The store is **available** only if it
has every missing block at dispatch. Worker selection and residency can
change between runs. Counts below are totals over seeds.

| Budget | Targets needing blocks | Available | Reads started | Installed | Local matches | New local matches | Cross-client | Shorter queue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 MiB | 1,076 | 4.6% | 49 | 46 | 25 | 7 | 16 | 19 |
| 1 GiB | 1,065 | 18.6% | 198 | 195 | 138 | 115 | 54 | 18 |
| 2 GiB | 1,099 | 56.4% | 620 | 617 | 494 | 424 | 156 | 32 |
| 4 GiB | 1,133 | 92.0% | 1,042 | 1,036 | 844 | 763 | 194 | 35 |
| 8 GiB | 1,161 | 99.5% | 1,155 | 1,146 | 932 | 837 | 198 | 38 |

- **Local match** means the read installed KV in time, demand used that
  worker and reused the full prefix locally. At 8 GiB, 214 installed
  reads missed this criterion because demand went to another worker.
- **New local match** means the same request ID lacked a full local
  prefix in B + routing. The control could still have used shared KV.
  Other requests can lose hits as routing and eviction change. At 512 MiB
  D2 recorded seven new matches yet lost 659 local tokens per replay on
  average across all demand.
- **Cross-client** counts matches using blocks published by another
  client. Only explicitly public prefixes are eligible.
- **Shorter queue** counts matches where the worker serving the hint's
  source request held a complete copy at dispatch and had more waiting
  requests than the target. This identifies a placement opportunity.
  It does not establish that the alternative would have been slower.

The last three columns overlap. The [controlled busy-worker
experiment](transfers.md#controlled-results) isolates one such move.

## Why did larger stores still have higher tails?

D2 traded less prefill work for more storage traffic. From 512 MiB to
8 GiB, mean uncached demand fell from 178,990 to 67,429 prompt tokens
per replay. Shared reads including preparation grew from 1,099 to
21,986 MiB. Mean shared block evictions fell from 13,044 to zero.
Even with zero evictions, six targets lacked required blocks at dispatch.

For each run, take the 50 requests with the highest TTFT. For the same
50 requests, measure the wait before first scheduling and the time
from there to the first token. The table combines 250 observations per
budget. These are means within the slowest 5%, separate from p95.

| D2 budget | External hits among slowest | Before scheduling | After scheduling |
| --- | ---: | ---: | ---: |
| 512 MiB | 66/250 | 82.386 ms | 50.995 ms |
| 1 GiB | 210/250 | 133.474 ms | 38.658 ms |
| 2 GiB | 238/250 | 142.312 ms | 38.671 ms |
| 4 GiB | 238/250 | 142.750 ms | 37.186 ms |
| 8 GiB | 242/250 | 141.143 ms | 37.142 ms |

The extra wait came before first scheduling. That interval includes
queueing, cache lookups and transfer dependencies. The slowest requests
can differ across runs. This comparison alone cannot assign a causal
cost to storage bandwidth. See the [earlier timing controls](ttft-analysis.md).

## Reproduction and limits

- Seeds 42–46 each generate 1,000 open-loop arrivals across eight clients.
  Hints reference earlier authorized submissions with 100 ms of notice.
  The two-worker [scenario](../../configs/blis/scenario.yaml) keeps 128 MiB
  of device KV per worker. Shared runs use 128 MiB of host memory per
  worker and one bounded store with `nvme_gen4` timing.
- A single transfer-enabled BLIS build runs three local controls and six
  shared policies per capacity. All 165 cold replays completed all
  165,000 demand submissions with zero demand preemptions. This reuses
  five traces, for 5,000 distinct demand inputs. All 20 overlapping
  request result files at 512 MiB matched the earlier transfer study.
- The report uses an illustrative TTFT threshold of 150 ms. At 8 GiB,
  the rate meeting it rose from 31.09 requests/s with B + routing to
  34.30 with D2. A + routing achieved 39.65. This measures a fixed
  offered load. Sustainable goodput and monetary cost remain open.

**Follow-up.** The [prefix study](prefixes.md) holds shared capacity
fixed and varies prefix length, sharing and client behavior, keeping
the local routing control throughout.
