# Do client hints change scheduling decisions?

In the 31 December 2026 pilot, KVCue routed around a busy worker with
no client hints. Advance scheduling made no difference to the chosen
worker on any of the 288 matched requests under uneven pressure.
A simple least-outstanding rule would have made the same selections
given the recorded loads. This workload does not establish a unique
benefit from KVCue.

## Two A100s

We reused the [worker-private setup](private-hardware.md) with two vLLM
workers, independent LMCache pools and a Dynamo frontend. The baseline
used Dynamo KV routing. The three experimental arms specified the
worker through Dynamo's pinning header. The gateway could count every
unfinished job, including the synthetic pinned background traffic.
A deployment with other traffic sources may lack that visibility.

| Policy | Mean p95 TTFT with A busy | Requests on A / B | Within 150 ms | Both busy, one seed |
| --- | ---: | ---: | ---: | ---: |
| Dynamo KV | 1,183.44 ms | 66 / 222 | 265 / 288 | 1,779.95 ms |
| Reactive scheduling | 106.77 ms | 0 / 288 | 288 / 288 | 1,788.68 ms |
| Advance scheduling | 108.07 ms | 0 / 288 | 288 / 288 | 1,757.88 ms |
| Advance scheduling with selective warming | 110.99 ms | 0 / 288 | 288 / 288 | 1,722.79 ms |

Each arm used 96 requests per seed. The uneven case averages per-seed
percentiles for seeds 67–69. The both-busy check used only seed 67.
Arm order rotated. Each trial changed one synthetic namespace token,
verified 24 cold primes on A, held out every seventh hint and used a
50 ms nominal arrival gap. The 16 timed trials took two minutes. The
private-cache isolation and restore probe passed before collection.

- In each uneven trial, Dynamo sent its five slowest requests to A
  during the [first pass through the prefixes](../findings.md#what-drove-the-routing-result).
  All 288 reactive choices matched the strictly smaller outstanding
  count. Reactive scheduling used 3,072 additional uncached prompt
  tokens across those trials. The 91% p95 reduction is specific to
  the tested workload and router settings.
- Selective warming sent 42 one-token jobs to B. Only 15 completed
  before the matching demand. Full prefix hits rose from 216 to 258,
  while p95 increased in all three trials versus advance scheduling.
- No warm-ups were dispatched when both workers were under pressure.
  The differences between the two hint arms there cannot be attributed
  to prefetch. The reactive arm was slightly slower than Dynamo.

## Policies and controls

The [reactive policy](../../src/kvcue/serving/intent.py) counts unfinished
jobs, adds a penalty when a worker has at least eight, and estimates
prefix presence from completed work. Advance scheduling adds a soft
placement preference 100 ms before demand, expires it after 500 ms
and checks load again at submission. Selective warming may additionally
prepare a missing prefix on a lightly loaded worker. The scoring weights
are exploratory. The small working set is assumed to fit on each GPU.

The [CPU simulation](../../scripts/serving/simulate_intent.py) models eight
independent slots per worker using median timings from the earlier
private-cache experiment. It omits continuous batching and eviction.
The locality proxy is a synthetic control. Only the hardware arm of this comparison ran Dynamo.
Across 40 fresh schedules (seeds 70–74, four arrival rates and two
pressure patterns), least-outstanding tied reactive p95 every time.
Advance scheduling won 0, tied 35 and lost 5. Selective warming won 5,
tied 30 and lost 5. These ties reflect a fixed-duration model.

The study leaves two questions open. Would this policy outperform a tuned
Dynamo router or least-outstanding on hardware? Would client hints change
placement if pressure shifted between workers before submission?

## Reproduce

From the repository root, `make results` summarizes the [hardware trials](../data/a100.csv).
The CPU model uses the [published median timings](../../configs/serving/a100-timings.json)
from the private-cache study. Choose fresh output directories.

```sh
make intent-sim ARGS="--out runs/intent-controls-new"
make intent-sim ARGS="--sweep --out runs/intent-controls-sweep-new"
```

With the original raw data, `make intent-report` validates the matched
plans, worker choices, counters and replies in `runs/a100-intent/measurements`.
To recalculate the CPU timings, add `--source runs/a100-private/measurements`
inside either command's `ARGS`.

For an approved hardware rerun follow the [private stack runbook](runbook.md#worker-local-hardware-validation).
After the isolation probe, substitute the following collection command
for `make private-study`. Keep the same shutdown procedure, then rebuild
the report with `make intent-report RUN=runs/intent-new`.

```sh
make intent-study RUN=runs/intent-new ARGS="--seeds 67 68 69 --namespace 9200"
```
