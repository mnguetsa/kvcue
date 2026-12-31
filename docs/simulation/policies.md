# Milestone 5 · Shared KV writes, bandwidth and retrieval

**Keep the duplicate write check. Use client hints selectively.** In
the 1,024-token case, the write check removed 63% of scheduled write
traffic while preserving the previous latency gain. With a 256 MiB/s
limit on speculative reads, client hints reduced mean time to first
token (TTFT) by 7.1% versus shared routing alone. P95 improved by only
0.043 ms. At 512 tokens with busier workers, hints increased p95.

[Reproduce the studies](parameter-sweeps.md#13-test-shared-io-policies) or read
the [architecture](../architecture.md#decision-006--decide-before-shared-transfers-start),
[study plan](../../src/kvcue/experiments/policy_study.py) and
[online decisions](../../src/kvcue/gateway/io_policy.py). All times are
BLIS simulations of synthetic workloads.

## 1. Can we avoid duplicate writes?

Before BLIS reserves host chunks and schedules a write, the directory
checks each full block key. It skips resident blocks and submits only the
rest. Pending writes from other workers are invisible until publication.
Entries can also be evicted between checking and completing a write.

The following pairs change only this check. They retain the same client
signals, routing and demand policy. Values are mean MiB per 400 requests
across seeds 47–56. Open means the gateway has no extra rate cap. It
still enforces concurrent transfer and token limits.

| Tokens · spacing | Speculative cap | Writes before | Writes after | Duplicate MiB before → after | Write reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| 512 · 1× | Open | 10,073.50 | 7,608.00 | 2,504.00 → 38.50 | 24.5% |
| 512 · 1× | 256 MiB/s | 9,094.00 | 7,608.00 | 1,524.50 → 38.50 | 16.3% |
| 1,024 · 6× | Open | 49,892.75 | 18,416.50 | 31,486.75 → 0 | 63.1% |
| 1,024 · 6× | 256 MiB/s | 31,162.50 | 18,438.75 | 12,733.25 → 0 | 40.8% |

All four comparisons reduced scheduled writes on every seed. At 1,024
tokens with open prefetch, mean TTFT changed from 60.450 to 60.451 ms
and p95 from 106.718 to 106.713 ms. BLIS models separate link directions
for reading and writing. The check itself costs no simulated time.
The result supports testing this optimization with measured directory
latency. It does not establish a hardware speedup.

A duplicate is an accepted block that added no new KV at completion.
The report counts rejected writes separately. The number of bytes
skipped during a filtered run can differ from the difference between
replays because changing one write can affect subsequent cache contents.

## 2. Is client information useful at equal bandwidth limits?

A single token bucket per replay starts with 320 MiB of credit shared
across workers and clients. Both predictors pay for each missing
block at dispatch. Reads that expire, are cancelled or fail still spend
credit. There are no partial speculative reads. Ordinary reads and writes
use the native storage links without spending speculative credit.

The client identifies a known compatible prefix 100 ms before submission
when possible. The [server predictor](prefixes.md#what-the-six-policies-measure)
uses the client's previous prefix and smoothed return interval. It sees
past requests only. Both use the same direct transfer rule and cache-aware
router. The tables below use filtered writes and normal demand retrieval.

### Longer prefixes at lighter traffic

At 1,024 tokens and 6× spacing on NVMe Gen4, client hints reduced mean
TTFT on **all ten seeds** against both the server predictor and shared
routing alone at each tested finite cap. Each row gives the mean over
seeds 47–56. Latencies are milliseconds. Total reads include speculation.

| Policy | Mean TTFT | p95 | p99 | Speculative MiB | Total read MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local routing | 96.026 | 119.201 | 126.040 | 0 | 0 |
| Shared routing | 74.165 | 106.847 | 133.043 | 0 | 38,890.00 |
| Server · 64 MiB/s | 74.182 | 106.844 | 132.614 | 3,930.25 | 42,447.00 |
| Client · 64 MiB/s | 72.764 | 106.824 | 131.248 | 3,967.50 | 39,686.00 |
| Server · 256 MiB/s | 74.086 | 106.857 | 132.377 | 13,853.50 | 51,673.50 |
| Client · 256 MiB/s | 68.909 | 106.804 | 130.032 | 14,944.75 | 41,600.00 |
| Client · open | 60.451 | 106.713 | 124.192 | 39,058.75 | 47,494.25 |

**Equal limits permit different spending.** At 256 MiB/s the client
spent 7.9% more speculative bytes than the server, but 19.5% fewer
total read bytes. At 64 MiB/s speculative spending differed by less
than 1%. The client advantage over the server narrowed from 5.18 ms
to 1.42 ms in mean TTFT.

**Where the time went.** At 256 MiB/s, mean wait for the first scheduled
batch fell from 36.87 ms with Shared to 31.60 ms with Client. Uncached
prompt tokens fell by only 0.44%. The measured gain is consistent with
fetching earlier. Relative to Shared, Client spent 7.0% more read bytes
and improved p99 on seven of ten seeds. Local routing still had a lower
average p99 than capped Client.

The client produced 787 matches in 938 speculative reads. The server
produced 44 in 889. A match requires successful installation and full
local reuse on the prepared worker. Of the 787 client matches, 407
used KV published by another client. Only three met the stricter
[shorter queue test](prefixes.md#did-the-two-intended-uses-of-shared-kv-occur).
Mean TTFT for the same requests without a linked client hint changed
from 107.72 to 107.62 ms. This workload gives little evidence about
queue relief or the effects of speculation on other users under overload.

### Shorter prefixes at busier workers

At 512 tokens and 1× spacing with the 256 MiB/s limit, Client beat Shared
on mean TTFT in five of ten seeds. P95 changes ranged from 16.49 ms
faster to 16.10 ms slower. Client and Shared both left 51,960.2 prompt
tokens uncached per replay. Client read 13.2% more bytes.

| Policy | Mean TTFT ms | p95 ms | p99 ms | Total read MiB |
| --- | ---: | ---: | ---: | ---: |
| Local routing | 164.902 | 298.589 | 356.088 | 0 |
| Shared routing | 141.098 | 225.523 | 281.554 | 17,406.25 |
| Server | 141.339 | 226.096 | 281.524 | 20,106.50 |
| Client | 139.378 | 226.107 | 284.075 | 19,707.00 |

Both length and arrival spacing differ between these two cases. Use
the [length sweep](prefixes.md#prefix-length-and-traffic) to compare
lengths at fixed traffic.

### Five fresh seeds with different signals

We repeated the 1,024-token case with 256 MiB/s on seeds 57–61. The
[profiles](prefixes.md#sharing-and-signal-quality) vary repeat visits or
combine variable lead time, wrong prefixes and abandoned turns. The
mixed and combined cases have identical final requests. Sticky changes
the requested prefixes to make recent history more predictive.

| Profile | Shared mean ms | Server mean ms | Client mean ms | Client p95 change vs Shared | Client p99 change vs Shared |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 74.549 | 74.143 | 69.203 | −0.030 ms | −4.009 ms |
| Sticky | 65.009 | 62.639 | 59.256 | −0.071 ms | +0.991 ms |
| Combined | 74.549 | 74.143 | 71.045 | −0.020 ms | −1.841 ms |

Client won on mean TTFT on all five seeds in each profile against both
controls. Imperfect signals reduced the mean gain over Shared from 5.35
to 3.50 ms. P95 moved by less than a tenth of a millisecond on average
in every profile. These results leave the value of more sophisticated
server predictors open.

## 3. When should demand fetch or recompute?

At the first shared hit that needs a new transfer, the worker can take
the normal read path, decline new remote reads, or apply a time estimate.
All three paths can reuse local and host hits. An already running read
can still serve demand. Declining a read leaves the scheduler free to
compute the missing prompt tokens.

```text
fetch estimate     = read time alone × (1 + competing readers)
                   + staging time alone × (1 + competing staging flows)
recompute estimate = resolved shared blocks × idle prefill time per block
```

Adaptive chooses retrieval only if the fetch estimate is lower. The
[calibration](prefixes.md#what-the-six-policies-measure) measured
786 µs/block for 512 tokens and 1,063 µs/block for 1,024. The estimate
uses only resolved shared hits at the first positive lookup. It stays
fixed through retries. In the three adaptive sticky arms, 2,255 of
3,406 requests that read shared KV at demand ultimately transferred a
different block count. The report tracks these differences.

### Matched devices

To separate device timing from overload, these tests hold arrivals and
prefixes fixed at 1,024 tokens and 24× spacing for all three devices.
They use no hints and filtered writes on seeds 47–51. Local routing
averaged 90.834 ms, with a p95 of 104.971 ms.

| Device | Fetch mean ms | Adaptive mean ms | Recompute mean ms | Fetch p95 ms | Adaptive p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVMe Gen4 | 71.100 | 71.100 | 92.197 | 106.627 | 106.627 |
| NVMe Gen3 | 84.203 | 84.203 | 92.197 | 106.627 | 106.627 |
| SATA SSD | 230.277 | 92.194 | 92.194 | 362.041 | 106.971 |

For 64 blocks on an idle link, the read and staging estimate was
25.52 ms on Gen4, 49.49 ms on Gen3 and 306.59 ms on SATA. The calibrated
prefill estimate was 68.03 ms. Adaptive chose retrieval for every NVMe
decision and recomputation for every SATA decision. On SATA it matched
the fixed recompute control. Local routing was slightly faster still.
These cases demonstrate the device crossover. A fixed per-device choice
could also achieve these results.

### Mixed decisions under load

The following comparisons keep write filtering on and hints off.
The decisions per replay are averages. The two Gen4 rows use ten seeds
and Gen3 uses the first five.

| Device · tokens · spacing | Fetch decisions | Recompute decisions | Normal p95 ms | Adaptive p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Gen4 · 512 · 1× | 214.5 | 9.2 | 225.523 | 230.880 |
| Gen4 · 1,024 · 6× | 244.3 | 0.0 | 106.847 | 106.847 |
| Gen3 · 1,024 · 6× | 237.4 | 1.6 | 114.477 | 113.828 |

On busy Gen4, all 92 refusals occurred with competing transfers.
The adaptive rule saved 2.3% of read bytes but left 4,659 more prompt
tokens uncached per replay and increased p95 by 5.36 ms. Adding capped
client hints gave the same direction of change, with p95 rising from
226.107 to 232.789 ms. On Gen3, p95 improved on only one of five seeds.

This prompted one final comparison. The adaptive estimator treats all
competing flows as active for the entire read and assumes idle compute.
The [projection experiment](#final-demand-decision) relaxes both assumptions.

## What these numbers cover

- Ten study directories contain 865 paired-policy replays of 400
  requests each. All 346,000 simulated requests completed. Controls and
  workloads recur across studies. These are repeated measurements on
  15 seeds. Each percentile is computed per replay and averaged across
  seeds. P99 on 400 requests is sensitive to a few observations.
- We retained the [prefix study settings](prefixes.md#scope-and-next-test)
  with eight clients, two workers, 8 GiB shared and 512 MiB host KV per
  worker. At 1×, arrival gaps are 10–40 ms. At 6× and 24× the gaps
  increase by those factors. All comparisons use cache-aware routing.
- The 80 original control replays for local, shared, unrestricted client
  and unrestricted server policies reproduced the previous per-request
  results byte for byte with filtering disabled. The
  [offline audit](../../src/kvcue/experiments/policy_audit.py) checks demand,
  charged speculative bytes, write outcomes and the decision behind
  each new shared read.
- The study uses simulated storage timing and zero-cost directory checks.
  Clock time in the Python process is outside simulated TTFT. The results
  do not measure hardware performance, sustainable goodput or financial cost.

## Final demand decision

**Freeze the simulator here.** The new `-projected` policy recovered the
loss on busy Gen4. Without hints its p95 matched the better fixed policy
on all five seeds in each setting. These observations support using fixed
policies as controls on hardware. They do not establish that a dynamic
rule beats a well-chosen fixed one.

At the first eligible demand lookup, BLIS copies its current link state.
It advances active flows and a hypothetical storage read, then the host
copy, allowing competing flows to finish. It sees no future arrivals.
Python estimates how much of this time could overlap other prompts on
the worker. With the fixture's 16-token blocks and cost in µs per block,

```text
recompute = candidate_blocks × cost
overlap   = min(recompute, floor(other_prompt_tokens × cost / 16))
visible   = max(0, projected_transfer_time − overlap)
fetch if visible < recompute
```

The cap limits credit to one candidate prefix. Other unfinished prompts
can include later queue entries or eventual cache hits, so the estimate
can be optimistic. A tie favors prefill. The projection applies only to
new demand reads. Speculative admission and routing are unchanged.

### Results on seeds 62–66

Each cell is the mean of five per-replay p95 TTFT values in ms. We ran
190 additional cold replays of 400 requests each. All 76,000 requests
completed. These are new draws from the same synthetic workload family.
See the [reproduction commands](parameter-sweeps.md#replay-the-final-decision).

| Storage · tokens · spacing | Signal | Fetch | Recompute | Adaptive | Projected |
| --- | --- | ---: | ---: | ---: | ---: |
| Gen4 · 512 · 1× | None | 231.732 | 339.560 | 239.462 | 231.732 |
| Gen4 · 512 · 1× | Client | 235.766 | 334.582 | 239.121 | 235.501 |
| Gen4 · 512 · 1× | Server | 229.640 | 343.254 | 238.354 | 230.474 |
| Gen4 · 1,024 · 6× | None | 106.991 | 125.077 | 106.991 | 106.991 |
| Gen3 · 1,024 · 6× | None | 116.267 | 125.077 | 116.267 | 116.267 |
| SATA · 1,024 · 24× | None | 357.387 | 107.011 | 107.011 | 107.011 |

With busy Gen4 and no hints the new rule accepted all 1,151 eligible
reads. The adaptive rule declined 49 in its own replays. The new rule
lowered p95 on four of five seeds versus adaptive, losing by 0.54 ms
on the fifth. It declined every SATA read and one Gen3 read. Decisions
change future cache contents, so totals can differ between policies.

At the same 256 MiB/s speculative cap, the client signal added 3.769 ms
to projected p95 relative to no signal on busy Gen4. The server predictor
reduced it by 1.258 ms. The [CPU test](../serving/cpu-transport.md) isolates the cost of
moving real KV before drawing further conclusions about advance signals.
