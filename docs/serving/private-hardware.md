# Do hints help with worker-local KV on two A100s?

**Keep hints off by default for this workload.** The adaptive policy
limited the harm from warming every eligible prefix. It did not establish
a repeatable speedup over the same stack with hints disabled.

We ran 18 short trials on 31 December 2026 using two A100 SXM4 40 GB GPUs,
Dynamo 1.8.0 with KV routing, vLLM 0.35.0 with prefix caching, Qwen3-0.6B
BF16 and LMCache 0.5.8. Each worker had its own 2 GiB host cache.
There was no shared cache or peer transfer. The timed trials took about
2 minutes 20 seconds in total on a single running deployment, excluding
startup, the isolation probe and shutdown.

## Results

Each latency is the mean of three per-seed percentiles in milliseconds,
measured from request submission to the first streamed token ID. Counts
sum across seeds. All 1,728 foreground requests, 540 background requests
and 567 warm-ups completed with verified prompts and workers.

| Background load | Hint policy | p50 | p95 | p99 | Unhinted p95 | Within 150 ms | Total uncached prompt tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A only | Off | 87.18 | 982.81 | 1,844.85 | 105.94 | 265/288 | 82,944 |
| A only | Always | 92.95 | 1,412.07 | 1,920.42 | 1,521.16 | 255/288 | 86,265 |
| A only | Adaptive | 89.16 | 1,026.71 | 1,934.17 | 100.56 | 265/288 | 86,085 |
| Both | Off | 851.82 | 1,769.81 | 1,970.55 | 1,683.28 | 9/288 | 75,264 |
| Both | Always | 1,193.55 | 1,813.01 | 2,001.93 | 1,713.39 | 0/288 | 93,945 |
| Both | Adaptive | 809.85 | 1,750.20 | 1,956.47 | 1,678.57 | 14/288 | 75,264 |

**One busy worker.** With unconditional warming, p95 rose 43.68% over
hints off. Adaptive admission reduced the increase to 4.47%. Its p95
changes were −311.75, +254.63 and +188.80 ms on seeds 67, 68 and 69.
It used 3.79% more uncached prompt tokens and met the 150 ms target
exactly as often as hints off. Each run has only 96 foreground requests
and 13 intentionally unhinted requests. Nearest-rank p99 and unhinted
p95 are therefore each the maximum in their respective samples.

**Both workers busy.** Zero of 249 unconditional warm-ups finished
before demand submission. They increased total uncached prompt tokens
by 24.82%. The adaptive policy skipped all 249 hints. Its 1.11% lower
mean p95 versus off reflects variation between runs with no warm-ups.
This comparison provides no evidence that prefetching sped up demand.

### Where did the slow requests go?

A owned the prefixes at the start of each trial. The experiment pinned
every accepted warm-up to B. Dynamo chose the destination of each real
request independently. Under uneven load, **the five slowest requests
in every trial went to A**. With 96 requests the fifth slowest sets p95.

| Policy under uneven load | Demand sent to A | Full prefix hits | Warm-ups | Finished before demand | Timely hits on B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 68/288 | 219 | 0 | 0 | 0 |
| Always | 88/288 | 284 | 249 | 190 | 126 |
| Adaptive | 74/288 | 235 | 69 | 65 | 43 |

A timely hit requires completion of the warm-up before the actual
submission, routing to B and reuse of the entire prefix. Some requests
could already have hit. More full hits coexisted with longer waits.
For example, A reached 10–11 waiting requests with hints off and 12–13
with unconditional warming. B peaked at one and two, respectively.
These associations do not identify the router's reason for any decision.

The strongest result in the [BLIS sweep](../simulation/local-load.md) came from
uneven pressure with spare capacity. This hardware test changed the
model, arrival pattern, prefix length, scheduler and router. It also
pinned warm-ups to B. The percentage gain from simulation did not
carry over. The [scheduling comparison](intent-scheduling.md) then tested whether
explicit worker selection changed the result.

## What did LMCache do?

A separate 13-second probe confirmed a cold miss on A, a same-prefix
hit on A, a miss on B and misses for changed private scopes. Both
engines reported 225,280 GPU KV tokens, or 14,080 blocks of 16 tokens.
To evict the GPU entry while preserving the host copy, the probe sent
946 cold requests of 240 tokens each to A. These prompts are shorter
than one 256-token LMCache chunk. In an isolated one-request window,
A then reported zero GPU hit tokens, 256 external hit tokens and one
local LMCache chunk read. The new private scope still missed and the
original scope recovered its prefix. No shared tier was configured.

**The timed trials recorded zero host restores.** A host restore works
under eviction, but this workload does not establish a performance
benefit from LMCache. The [wider hardware plan](worker-local.md#planned-serving-comparisons)
still includes direct vLLM, GPU-only and reuse-disabled controls.

## Replay design

- Use the [same pinned image and model](deployment.md#pinned-configuration)
  for all arms. Rotate arm order across three seeds. Change the first
  synthetic token to separate namespaces on the running deployment.
  Hold prompt lengths, remaining IDs, arrival schedules and output
  budgets fixed within a comparison. Check that all 432 priming
  requests missed. Other cache occupancy and router state can persist.
- Prime 24 public 1,024-token prefixes on A. Eight synthetic clients
  request four shuffled passes through the prefixes. Each demand adds
  16 tokens and requests up to four output tokens. Arrivals start at
  300 ms and are spaced 50 ms apart. At 0, 1,700 and 3,400 ms, submit
  eight, six and six 96-output-token jobs per pressured worker.
- Offer an accurate hint 100 ms before each eligible demand. Hold out
  every seventh request. Use only a known prefix plus one dummy token
  for a one-token warm-up. Exclude priming from measured costs. Include
  pressure and all dispatched warm-ups in the total prefill estimate.
- [Adaptive admission](../../src/kvcue/serving/adaptive.py) uses the last
  observed queue and running counts, live outstanding requests and pinned
  pressure. Decline if B has a queue, the load sample is over 350 ms old,
  or the work would consume reserved scheduler capacity. Allow at most
  two concurrent warm-ups and one per client. Suppress an active prefix
  or a prefix recently completed on B for 500 ms. These are exploratory
  settings for two workers with eight sequence slots each.
- [Rebuild the report](runbook.md#worker-local-hardware-validation) from
  individual replies and metric snapshots. Worker success, prompt and
  hit counters reconciled with all timed requests. GPU telemetry was
  recorded separately. Scheduler occupancy and GPU activity measure
  different things.

The sample is short, synthetic and drawn from one machine. It does not
estimate sustainable throughput, production cost or a universal admission
threshold. No new instance was provisioned.
