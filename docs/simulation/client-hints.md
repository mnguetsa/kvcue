# Milestone 3 · Client hints and shared KV

The [Python gateway](../../src/kvcue/gateway/signals.py) accepts independent
client hints before demand. Two clients can use an approved common prefix.
One client can also retrieve its own prefix on another worker when the
original worker is busy. These are separate reasons to use shared storage.
The [runbook](shared-experiments.md#8-replay-client-hints) reproduces the experiments.

**Measured in BLIS.** Early hints improved follow-up latency in both
controlled cases. The eight-client workload showed higher p95 latency with
hints in every paired comparison. All runs used the existing load-based
router, two workers and the [milestone 2 configuration](shared-cache.md).

## Relationship to LLM-Prefetch

[LLM-Prefetch, ISCAIT 2026](https://ieeexplore.ieee.org/abstract/document/11477382)
uses the start of user input to signal the backend to prepare conversation
prefixes during idle periods. Its abstract reports a **36% reduction in TTFT**
in its evaluation. The abstract does not identify that number as a p95
result. We use its early-signal idea and include local preparation as a
control. KVCue has its own workloads, storage model and measurements. We
have not reproduced the paper's implementation or calibrated the simulator
to its reported improvement.

KVCue asks what happens when several clients send signals, the source
and destination workers differ, and speculative work competes with demand.
The gateway in this experiment limits reservations but cannot restrict warm-ups to
idle workers. This distinction matters under load. The later
[direct transfer experiment](transfers.md) exercises a separate path
that can decline a read before it consumes bandwidth.

## Controlled experiments

For each fixture we replay the same demand IDs, prompts, lengths and
arrival times. The numbers below are TTFT from **final submission** for
the indicated follow-ups. A and C use local KV only. B and B + hints
have the same additional host and shared capacity.

| Condition | Two clients, each follow-up | Busy source, follow-up | Extra prompt tokens computed, two clients / busy source |
| --- | ---: | ---: | ---: |
| A · local | 47.609 ms | 47.609 ms | 0 / 0 |
| B · shared on demand | 46.436 ms | 44.444 ms | 0 / 0 |
| C · local preparation | 35.064 ms | 35.064 ms | 514 / 257 |
| B + hints · shared preparation | 37.064 ms | 37.064 ms | 2 / 1 |

**Cross-client reuse.** In the [two-client trace](../../configs/traces/multi-client.json),
alpha publishes prefix 3 on worker 0 and beta publishes prefix 8 on worker 1.
Both groups are public. Alpha signals for 8 at 400 ms and beta for 3 at
405 ms. The two warm-ups overlap. Each reads 16 blocks (40 MiB) published
by the other client on the other worker. Their completion times are
440.422 and 445.422 ms. At 601 and 606 ms each final request reuses all
256 prefix tokens locally. The on-demand control uses the same placements
and reads the same 80 MiB after demand.

**Private prefix, busy source.** The [backlog trace](../../configs/traces/busy-worker.json)
keeps every prefix private. A constructed burst of 24 short and long requests
leaves worker 0 with 12 outstanding requests at 401 ms, four still waiting
for their first scheduled batch. Worker 1 has none. It reads alpha's 40 MiB
from the shared store, finishes preparing at 438.430 ms and serves alpha's
follow-up at 601 ms. No block came from another client. Worker 1 serves the
same demand in B, so the comparison isolates the timing of preparation.
The backlog counts use observed worker assignment and request intervals
after replay. They are estimates of outstanding and unscheduled work.

**Costs and counterexamples.** Local preparation was 2 ms faster for
these follow-ups, but computed each full prefix again. Shared preparation
saved that work. With only 20 ms of notice, both fixtures scheduled twice
the read volume of B and returned to B's follow-up latency. A cancellation
before dispatch left ordinary demand intact. Neither fixture improved
all-demand p95. These small probes establish behavior, not a population
tail-latency estimate.

## Sustained traffic

The [generator](../../src/kvcue/experiments/workload.py) assigns the original
1,000 arrivals round-robin to eight clients. Groups 0–7 are public and
8–15 private to each client. Each client signals only when a compatible
prior request was already submitted at hint time. Publication may still
be pending. The TTL is 500 ms. Each seed and lead time gets a matched
pair with signaling enabled and disabled. All 20 runs completed all demand.

| Notice | p95 change vs B across seeds 42–46 | Dispatched | Local matches | Matches with cross-client reads |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | +5.891 to +12.678 ms | 2,084 | 939 | 0 |
| 200 ms | +5.637 to +18.104 ms | 1,119 | 516 | 21 |

Counts are pooled over five seeds per row. The ranges show minimum and
maximum paired differences. At 100 ms, 44 of 45 warm-ups that accepted
blocks from another client were late. The remaining warm-up finished on
a different worker from demand. At 200 ms, the longer reservations reduced
admissions and 595 warm-ups finished on a different worker from demand.
A longer lead also changes which prior prefixes are known. Compare each
row to its own control. The [routing study](routing.md) tests target
selection and the cost of sending demand to a prepared but busy worker.

## Replay contract

Version 1 traces continue to work. A version 2 trace adds client IDs,
`public_prefixes` and `hints`. It represents one trusted synthetic tenant
and model. A private prefix group generates different synthetic tokens for
each client. The allowlist is configured by the experiment owner. Each
hint carries a client-scoped `event_id`, `arrival_us`, prior `source_id`
and `ttl_us`. Optional `cancel_us` records abandonment. An optional
`request_id` links the final request at submission. Omit it for an unused
signal. The gateway resolves the source from previously submitted requests
and uses only the known prefix. It never submits the source's private suffix.

1. A repeated event ID from the same client is idempotent. Reject unknown
   or private foreign prefixes. Suppress duplicate active work for an
   equivalent authorized prefix. Reserve at most one hint per client,
   two overall and 512 prefix tokens total. Cap lifetime at one second.
2. Dispatch after 1 ms. A cancellation, expiry or linked demand at or
   before dispatch suppresses the job. Otherwise the earliest of those
   events becomes the native warm-up deadline. In-flight work may still
   consume bandwidth. BLIS controls local eviction and cache retention.
   The reservations bound speculative submissions. They do not pin memory.
3. BLIS replay accepts inference requests. The gateway therefore issues
   the prefix with one synthetic suffix token and one output token.
   The engine can use local KV, retrieve blocks or recompute on a miss.
   It also charges scheduling, compute and writes. This models preparation
   with an inference request. A dedicated transfer API would have different
   costs. There is no live HTTP service or production authentication here.
4. The router chooses independently for the warm-up and final demand.
   Demand keeps its own ID, prompt, deadline and arrival, even on failure.
   It always uses the engine's normal matching and fallback logic.

## Reading the evidence

- `raw/hints.jsonl` records one ticket per distinct client and event ID.
  `ready_us` is the completed warm-up's end time. A `local_match` requires
  completion strictly before linked demand, a matching prefix and client,
  the same worker, and full local prefix reuse. Existing local hits and
  speculative recomputation can also produce a match.
- `raw/storage.jsonl` records original block publishers in `source_clients`
  and `source_blocks`. Cross-client bytes count accepted blocks published
  by another client. Cross-worker bytes track a different worker. The
  same block may qualify for both. Never sum them as independent traffic.
  A cross-client match also requires an accepted cross-client read and
  disk tokens credited to that warm-up by BLIS. This is request-level
  evidence. It does not show which individual block reduced latency.
- `results.jsonl` and TTFT percentiles include demand only. Storage totals
  include all jobs. `backend.prefetch` separates speculative reads and
  counts compute for completed warm-ups only. Timed-out work may still
  cost compute. Unmatched bytes describe jobs without a local match,
  including jobs whose cached data could help some later request.
