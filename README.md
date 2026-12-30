# KVCue

**Client-Driven KV Cache Prefetching and Cache-Aware Routing for Distributed LLM Serving**

While a user types a follow-up message, a chat client can signal which
conversation is about to resume. KVCue explores whether a serving system can
use that time to load the conversation’s key–value (KV) cache onto a worker
before the user presses Send.

**[Milestone 7](docs/serving.md) has a two-worker experiment driver.
Live GPU results are pending.** The simulator study is frozen.
[Milestone 6](docs/hardware.md) verified KV reuse between two CPU
processes with Qwen3-0.6B. In the simulator, multiple clients send
hints to a Python gateway before their final prompts arrive. Two
simulated vLLM workers share bounded KV storage for two reasons.

- A different client can reuse a common, explicitly shared prefix, such as a
  public system prompt. Each client's private prefixes stay separate.
- When the worker holding a prefix has a long queue, another worker can
  retrieve the prefix and serve the client.

BLIS runs the embedded llm-d router. It balances active requests by default.
The cache-aware policy also considers queue depth and local KV blocks.
BLIS timings are simulated. The separate CPU test measures wall time.

## Run the baseline

**[Follow the runbook](docs/runbook.md)** to set up BLIS, trace a cache hit,
replay a run, and see what changes when you halve the cache budget.

Use Python 3.11 or newer and Make. From the repository root, build the
[pinned BLIS simulator](https://github.com/inference-sim/inference-sim/tree/v0.26.3)
once with Git and Go 1.27.4. If you have the matching executable, set
`KVCUE_BLIS` to its path and skip the build. Python needs no third-party
runtime packages, GPU, model weights, or network services.

```sh
make setup-blis
make baseline ARGS="--requests 10"
make baseline ARGS="--seed 42 --out runs/example"
make baseline ARGS="--trace runs/example/trace.json --out runs/replay"
cmp runs/example/results.jsonl runs/replay/results.jsonl
```

The [experiment report](docs/runbook.md#read-the-report) shows wait times,
worker load, cache reuse and possible cross-worker misses. Saved runs include
`report.md` and the original JSON files. Use `make baseline FORMAT=json`
for JSON on stdout.

```sh
make report RUN=runs/example
make report RUN=runs/example COMPARE=runs/replay
```

These commands read saved results without starting BLIS. Comparisons require
the same input trace. The [runbook](docs/runbook.md#5-halve-the-cache-budget)
shows how to change the KV budget and compare the resulting latencies.

## Run the shared-cache experiment

Build the separate storage-enabled BLIS executable once on macOS or Linux.
The [two-request trace](configs/traces/cross-worker.json) demonstrates one
worker retrieving a prefix that the other published.

```sh
make setup-shared
make shared ARGS="--trace configs/traces/cross-worker.json"
make shared ARGS="--trace runs/example/trace.json --out runs/shared"
make report RUN=runs/example COMPARE=runs/shared
```

In the [seed 42 comparison](docs/shared-cache.md), token reuse increased
from 55.76% to 62.42% while p95 time to first token rose from 79.989 ms to
154.946 ms. See the [runbook](docs/runbook.md#6-test-shared-storage) for
capacity controls, fault injection and how to verify the transfer.

## Run the client hint experiments

```sh
make prefetch
make prefetch TRACE=configs/traces/busy-worker.json
make hint-study ARGS="--out runs/hint-study --seeds 42 43 44 45 46"
```

In the [two-client experiment](docs/client-hints.md), each follow-up took
37.064 ms with early preparation versus 46.436 ms on demand. With eight
clients under sustained load, hints increased p95 TTFT across all five seeds.
The [runbook](docs/runbook.md#8-replay-client-hints) shows how to verify
the original publisher, worker backlog, extra computation and failed hints.

## Compare routing with and without hints

After `make setup-shared`, run the same burst with hints off and on, then
compare all policies on three controlled traces and an eight-client workload.

```sh
make shared ARGS="--trace configs/traces/hot-prefix.json --routing cache-aware"
make prefetch TRACE=configs/traces/hot-prefix.json ARGS="--routing cache-aware"
make routing-study
```

In the [five-seed study](docs/routing.md), cache-aware routing alone reduced
p95 TTFT by **26.8–30.1%** versus load-only routing with shared storage.
Adding one-token warm-ups with 100 ms notice increased p95 by 0.414–5.421 ms.
The [runbook](docs/runbook.md#9-compare-routing-policies) shows how to
reproduce the study and inspect each worker's score.

## Compare direct transfers and adaptive admission

The [transfer experiments](docs/transfers.md) use a separate BLIS build
that can read shared KV into the simulated GPU cache without generating
tokens. The Python gateway can also decline a read based on worker load,
memory, link contention and expected notice.

```sh
make setup-transfer
make prefetch TRACE=configs/traces/busy-worker.json ARGS="--routing cache-aware --preparation transfer"
make prefetch TRACE=configs/traces/competing-reads.json ARGS="--routing cache-aware --preparation adaptive"
make transfer-study
```

In the busy-worker trace, a 40 MiB read finished before submission and
reduced follow-up TTFT from 44.444 to 37.064 ms. Across five sustained
workloads at 512 MiB, neither direct policy consistently reduced p95. The
[runbook](docs/runbook.md#10-test-direct-kv-transfers) shows how to
inspect an individual read and reproduce the comparisons.

## Sweep shared cache capacity

With the transfer build above, run one seed across 512 MiB, 1 GiB, 2 GiB,
4 GiB and 8 GiB. See `runs/capacity-study/report.md` for the comparisons.

```sh
make capacity-study
```

In the [five-seed study](docs/capacity.md), direct reads reduced p95
TTFT at every tested size from 1 to 8 GiB compared with cache-aware
routing at the same size with hints off. At 1 GiB, mean p95 fell from
154.971 to 143.432 ms. Local-only cache-aware routing was fastest overall
at 89.373 ms. The [runbook](docs/runbook.md#11-sweep-shared-cache-capacity)
shows how to reproduce all 165 runs and inspect the paired results.

## When do client hints help?

The [prefix study](docs/prefixes.md) varies prefix length, traffic, sharing,
repeat visits and signal quality. It compares client hints with an
arrival predictor that only sees past requests. Run the default sweep
with the current transfer extension.

```sh
make setup-transfer
make prefix-study
```

At 512 tokens, a follow-up test on ten new seeds measured mean p95 TTFT
of **298.59 ms** with local routing, **225.67 ms** with shared routing
and **222.96 ms** with direct client prefetch. Most of the gain came from
shared caching. Direct prefetch increased read volume by 34% over shared
routing alone. At 1,024 tokens and one sixth the request rate, direct
prefetch reduced mean TTFT by 18.5% and p99 by 6.7% relative to shared
routing, but p95 barely changed and write volume rose by 167%.
[Duplicate writes](docs/prefixes.md#why-did-write-traffic-grow) accounted
for 63% of the direct policy's scheduled write bytes in that case.
The [runbook](docs/runbook.md#12-test-prefix-length-and-client-signals)
explains the controls and how to inspect a particular decision.

## Reducing shared traffic

The [I/O policy study](docs/policies.md) tests three decisions. It checks
which KV blocks are already published before scheduling a write, gives
client hints and server predictions equal bandwidth limits, and compares
remote retrieval with recomputation at request time.

```sh
make setup-policy
make policy-study
```

At 1,024 tokens and lighter traffic, filtering reduced scheduled writes
by **63.1%** for unrestricted client prefetch. With a 256 MiB/s limit,
client hints cut mean TTFT from **74.16 to 68.91 ms** relative to shared
routing alone. The p95 gain was 0.043 ms. On busy 512-token runs, capped
hints increased p95. On slow SATA storage the dynamic policy correctly
chose recomputation. On busy NVMe it sometimes gave up useful reads.

In the [final 190 replays](docs/policies.md#final-demand-decision),
accounting for remaining transfers and queued prefill brought busy Gen4
p95 down from 239.46 to 231.73 ms without hints. This matched normal
retrieval. The [runbook](docs/runbook.md#13-test-shared-io-policies)
covers the controls and reproduction commands.

## Validate real KV on CPU

With uv available, use the [hardware runbook](docs/runbook.md#14-validate-kv-on-cpu).
Setup downloads the model once into a separate environment. BLIS is optional.

```sh
make setup-hardware
make test-hardware
make validate-cpu
```

The [first measurements](docs/hardware.md) reproduced eight greedy tokens
and their logits at both prefix lengths. A 100 ms lead would have covered
all six 128-token restores and none of the six 512-token restores on this
machine. The CPU test measures the work a hint could hide. It does not
test a live client or GPU serving stack.

## Test Dynamo, vLLM and LMCache

The [serving study](docs/serving.md) holds Dynamo routing fixed across
four arms. It compares local KV, shared LMCache retrieval, a history-only
predictor and client hints. Preview both scenarios locally with no GPU.

```sh
make test-serving
make serving-plan
```

For real measurements, use the [GPU deployment guide](docs/serving-deploy.md)
and [study commands](docs/runbook.md#15-run-the-two-worker-serving-experiment).
The local tests use synthetic responses. The runner is research software
for an isolated two-GPU host.

## Test the project

Run `make check` with all four executables for lint, formatting and simulator tests,
or `make test-core` without BLIS. These use uv and the committed Python
lockfile. If uv is missing, run `python3 -m venv .venv` then
`.venv/bin/python -m pip install uv`.

## Project map

| Start here | What you can change |
| --- | --- |
| [Scenario](configs/blis/scenario.yaml) | Modeled hardware, worker limits, and KV capacity |
| [Routing policies](src/kvcue/adapters/blis_routing.py) | How llm-d weighs load, queue depth and local prefix reuse |
| [Contracts](src/kvcue/contracts.py) | Requests, results, and the backend interface |
| [Adapters](src/kvcue/adapters/) | How an external tool executes the trace |
| [Shared cache](src/kvcue/cache/shared.py) | Block identity, admission, LRU eviction and read validation |
| [Python gateway](src/kvcue/gateway/) | Client signals, permission checks, admission, expiry, cancellation and readiness |
| [Experiments](src/kvcue/experiments/) | Traffic generation, replay, validation, and metrics |
| [Hardware validation](src/kvcue/validation/) | Tensor transport, numerical checks and CPU timing |
| [Serving study](src/kvcue/serving/) | Live HTTP adapters, probes, open-loop traffic, counters and offline reporting |
| [Reports](src/kvcue/experiments/reporting.py) | Terminal charts, Markdown output and comparisons |
| [Tests](tests/) | Unit checks and end-to-end replay |

See the [architecture guide](docs/architecture.md) for how to add or remove a
tool and the [experiment protocol](docs/baseline.md) for trace replay and
measurement definitions.

## Research question

> Under what workload and resource conditions does client-driven KV cache prefetching improve on cache-aware routing alone, and how can the serving system identify those conditions before it starts a transfer?

The conversation history forms a shared prefix of successive prompts. A worker
that already holds the KV blocks for that prefix may have a long queue. An idle
worker could fetch the same blocks from shared storage or recompute them.
KVCue will study when each choice pays off and how much advance notice changes
the answer.

## Proposed design

1. **Signal an upcoming request.** The client sends an optional reference to a
   known conversation prefix. It can keep unfinished text on the device.
2. **Prepare a worker.** The Python gateway checks authorization, cache locations,
   queue depth, and free memory. If a transfer looks worthwhile, a worker
   fetches missing blocks from a shared cache that can hold state produced by
   other workers. Foreground requests take priority over speculative transfers.
3. **Route the final request.** The gateway reassesses worker load and cache
   readiness when the prompt arrives. The chosen worker verifies the exact
   token prefix and model compatibility before reuse. It can fetch or recompute
   missing blocks even if the hint was absent, late, or wrong.

See the [architecture diagram](PROJECT_CONTEXT.md#logical-architecture) for the
gateway, cache directory, workers, and storage paths.

## Evaluation plan

Replay the same seeded request trace across the variants and controls.

| Variant | Cache access | Action on client hint | Routing |
| --- | --- | --- | --- |
| A · Local baseline | Each worker reuses its own KV blocks | None | Ordinary load balancing |
| A + routing | Local blocks only | None | Weigh active requests, queue depth and local prefix coverage |
| B · Shared cache | Workers can also fetch shared blocks on demand | None | Same as A |
| C · Local preparation | Local blocks only | Warm the known prefix with one output token | Same as A |
| B + hints | Local and shared blocks | Warm the prefix with shared retrieval enabled | Same as A |
| B + routing | Local and shared blocks | None | Weigh active requests, queue depth and local prefix coverage |
| D1 · Original D | Local and shared blocks | Warm the prefix with shared retrieval enabled | Same as B + routing, scored independently at warm-up and demand |
| D2 · Direct transfer | Local and shared blocks | Retrieve missing blocks when feasible | Python selects a transfer target, llm-d routes demand |
| D3 · Adaptive transfer | Local and shared blocks | Apply additional admission checks before reading | Same as D2 |

C measures speculative computation. B + hints and D1 also allow the warm-up
to load blocks from another worker's published KV. All three use a synthetic
one-token request that competes for resources. The final prompt arrives independently.

Keep worker resources, offered load, and model timing fixed within each
comparison. Report storage capacity by tier and separate cold and warm runs.
Vary hint lead time, abandonment, prefix reuse, memory limits, bandwidth, and
traffic intensity across experiments.

### What to measure

- **Tail latency.** Measure p95 and p99 time to first token (TTFT) from final
  request submission. Record hint lead time separately, along with queue time,
  time spent waiting for cache transfers, errors, and timeouts.
- **Redundant computation.** Count prefix tokens recomputed during prefill
  despite prior compatible KV state. Track local reuse, shared reuse, and
  speculative work.
- **Resource trade-offs.** Report throughput, network bytes, unused prefetched
  bytes, evictions, and load imbalance. Estimate serving cost separately,
  including the cost of shared storage and transfers.

## Roadmap

Run and review the GPU experiments first. Once the results are official,
the [release roadmap](docs/release-roadmap.md) covers an installable,
production-ready KVCue release candidate followed by repository cleanup
and preservation of the research record.
