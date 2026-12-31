# When do local client hints help?

**The largest repeatable p95 gain appeared when one worker had spare
capacity.** At the same offered rate, hints improved p95 by 12.85%
with uneven background traffic and 2.6% with balanced traffic in the
repeat study. When both workers were nearly continuously busy at
the higher rate, hints increased p95 in every repeat.

This is a CPU simulation of local KV warming with BLIS and its embedded
llm-d router. A [two-A100 follow-up](../serving/private-hardware.md) tested
worker-private LMCache and Dynamo under two burst patterns. It found
no repeatable latency advantage from adaptive hints.

## Repeat study

We selected three arrival rates after the initial sweep and replayed
each on ten new seeds (47–56). Each row averages per-seed p95 time to
first token in milliseconds across 1,000 foreground requests per run.
A and B show the mean engine busy share without hints. The gap is the
nominal mean time between foreground arrivals. Shorter gaps increase load.

| Background | Gap | A / B busy | Off | On | Change | Seeds faster | Unhinted p95 change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced | 280 ms | 68.2% / 68.8% | 68.85 | 67.07 | −1.78 | 10/10 | +6.79 |
| Uneven | 280 ms | 92.2% / 43.5% | 61.47 | 53.57 | −7.90 | 10/10 | −1.83 |
| Balanced | 125 ms | 99.0% / 99.2% | 70.99 | 70.52 | −0.48 | 8/10 | +2.42 |
| Uneven | 125 ms | 99.8% / 81.1% | 70.21 | 69.27 | −0.94 | 9/10 | +2.69 |
| Balanced | 70 ms | 99.5% / 99.7% | 71.60 | 73.61 | +2.00 | 0/10 | +7.84 |
| Uneven | 70 ms | 99.7% / 97.4% | 72.89 | 77.73 | +4.85 | 0/10 | +11.53 |

Changes use unrounded values. Each seed has 142 deliberately unhinted
foreground requests. The same positions are measured in both arms.

### What changed on the uneven runs?

- **280 ms.** The router sent most foreground traffic to B even without
  hints. Full prefix hits rose from 308 to 755 per 1,000 requests on
  average. Every seed improved by 5.01 to 9.22 ms. Foreground p99 fell
  from 70.06 to 61.88 ms. Total prompt tokens charged for prefill rose
  by 7.6%, including the cost of speculative work.
- **125 ms.** Average p95 improved by less than 1 ms. Foreground p99 rose
  by 3.99 ms and unhinted p95 rose by 2.69 ms. The trade-off is weak.
- **70 ms.** Full prefix hits rose from 311 to 790 per 1,000, yet p95
  increased by 2.19 to 6.81 ms in every seed. The median fell from
  62.72 to 57.14 ms. Reporting only hit rate or median latency would
  hide the cost to slower requests.

**Decision.** Keep local warming experimental. The [A100 follow-up](../serving/private-hardware.md)
tested admission based on spare capacity and measured extra prefill
and latency for clients without hints. These observations
cannot set a universal utilization threshold. A high busy share can
occur with little waiting, and these comparisons do not establish that
a specific prefix owner had a queue at the instant a hint arrived.

## Initial sweep

Seeds 42–46 used eight steady arrival rates and a separate burst
condition. Each cell below shows the mean paired p95 change in ms
with cache-aware routing. Negative values favor hints.

| Gap | Balanced A / B busy | Balanced change | Uneven A / B busy | Uneven change |
| --- | ---: | ---: | ---: | ---: |
| 2,100 ms | 9.9% / 9.9% | −0.19 | 15.0% / 4.8% | −0.24 |
| 700 ms | 29.9% / 29.5% | −0.16 | 43.5% / 15.8% | −0.24 |
| 416 ms | 49.5% / 49.0% | +0.69 | 69.3% / 29.4% | −0.13 |
| 280 ms | 68.8% / 68.5% | −2.08 | 92.4% / 43.7% | −7.90 |
| 170 ms | 90.5% / 89.8% | −1.23 | 99.9% / 66.8% | −4.97 |
| 125 ms | 99.0% / 99.2% | −0.63 | 99.8% / 80.9% | −0.71 |
| 70 ms | 99.5% / 99.7% | +2.27 | 99.7% / 97.6% | +4.79 |
| 55 ms | 99.5% / 99.6% | +3.15 | 99.6% / 98.8% | +3.58 |
| 125 ms with bursts | 65.4% / 65.8% | −3.85 | 70.7% / 65.1% | −1.86 |

The burst case packs the same background jobs into groups of up to
12 spaced 30 ms apart. With uneven bursts, background p95 delay to
first scheduling was 437 ms without hints. Foreground p95 improved
1.86 ms, while unhinted p95 rose 2.28 ms. Do not equate the busiest
worker's activity with the benefit of a hint.

A second control zeroed the prefix weight while retaining load and
queue scoring. With uneven pressure at 280 ms, hints improved p95 by
4.18 ms in that control versus 7.90 ms with cache-aware routing.
At 70 ms the respective penalties were 7.09 and 4.79 ms. The available
capacity mattered under both routing policies.

## Measurement protocol

- [Generate](../../src/kvcue/experiments/local_load.py) open-loop traffic
  from eight clients. Each foreground prompt has a 256-token prefix,
  a 16–64 token suffix and 4, 8 or 16 output tokens. Public and private
  scopes retain the existing workload semantics. Every seventh turn
  sends no signal. Other turns can hint 100 ms before arrival if a
  compatible source was submitted before the hint.
- Two short primers create distinct background sessions. A and B refer
  to their actual assigned workers. Session affinity steers 500 jobs
  of 32 input and 48 output tokens either 250/250 or 500/0. The first
  two requests are excluded from both measured cohorts. Only
  background requests use session affinity. Changing background
  sessions changes synthetic suffix IDs. Each background job had zero
  prefix reuse. The router independently scores foreground requests
  and warm-ups. Hints and arrivals are fixed within each pair.
- The [BLIS scenario](../../configs/blis/scenario.yaml) models two
  Llama 3.1 70B FP8 replicas, each with four H200s, eight active
  sequences and a 128 MiB KV pool. A pilot on seed 101 selected rates
  near 10%, 30%, 50%, 70%, 90% and full engine activity. Busy share is
  the fraction of the measured replay window spent on engine steps.
  It includes warm-ups and drain time. It does not measure physical
  GPU compute utilization or establish maximum sustainable throughput.
- [Validate](../../src/kvcue/experiments/load_report.py) every foreground
  and background result, recheck the traces, verify background
  placement and reject shared retrieval. Time starts at submission.
  Use nearest-rank percentiles and paired differences. Prefill counts
  include all prompt tokens BLIS charged at first scheduling, including
  timed-out warm-ups. They do not measure energy or cost.
- Across the two studies, 480 replays completed 480,000 foreground
  requests, 240,000 background jobs and 960 primers. All 103 timeouts
  were speculative warm-ups out of 185,242 dispatched. No demand
  preemptions occurred. The repeat uses new seeds on the same
  simulator. It is not independent hardware confirmation.

See the [runbook](runbook.md#local-load-sensitivity) to reproduce the
comparison and open the interactive reports.
