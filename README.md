# KVCue

**Client-Driven KV Cache Prefetching and Cache-Aware Routing for Distributed LLM Serving**

While a user types a follow-up message, a chat client can signal which
conversation is about to resume. KVCue explores whether a serving system can
use that time to load the conversation’s key–value (KV) cache onto a worker
before the user presses Send.

**Milestones 1 and 2 run on CPU.** The Python runner compares local KV caching
(A) with on-demand retrieval from bounded shared storage (B). Both use BLIS,
two simulated vLLM workers and the same load-based llm-d router. All timings
are simulated. Client hints and cache-aware routing are planned.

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

Run `make check` with both executables for lint, formatting and all tests,
or `make test-core` without BLIS. These use uv and the committed Python
lockfile. If uv is missing, run `python3 -m venv .venv` then
`.venv/bin/python -m pip install uv`.

## Project map

| Start here | What you can change |
| --- | --- |
| [Scenario](configs/blis/scenario.yaml) | Modeled hardware, worker limits, and KV capacity |
| [Routing policy](configs/blis/load-only.yaml) | How the embedded llm-d router selects workers |
| [Contracts](src/kvcue/contracts.py) | Requests, results, and the backend interface |
| [Adapters](src/kvcue/adapters/) | How an external tool executes the trace |
| [Shared cache](src/kvcue/cache/shared.py) | Block identity, admission, LRU eviction and read validation |
| [Experiments](src/kvcue/experiments/) | Traffic generation, replay, validation, and metrics |
| [Reports](src/kvcue/experiments/reporting.py) | Terminal charts, Markdown output and comparisons |
| [Tests](tests/) | Unit checks and end-to-end replay |

See the [architecture guide](docs/architecture.md) for how to add or remove a
tool and the [experiment protocol](docs/baseline.md) for trace replay and
measurement definitions.

## Research question

> Can client-driven KV cache prefetching combined with shared external cache storage and cache-aware routing reduce tail latency and redundant computation in distributed LLM inference systems under constrained memory and network resources?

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

Replay the same seeded request trace across four configurations.

| Variant | Cache access | Action on client hint | Routing |
| --- | --- | --- | --- |
| A · Local baseline | Each worker reuses its own KV blocks | None | Ordinary load balancing |
| B · Shared cache | Workers can also fetch shared blocks on demand | None | Same as A |
| C · Local preparation | Local blocks only | Retain or prepare a prefix on one worker | Prefer the prepared worker |
| D · KVCue | Local and shared blocks | Prefetch shared blocks before submission | Weigh cache readiness, queue depth, and capacity |

Variant C will test local preparation without transferring blocks between
workers. The exact preparation policy is still open. To separate the effects
of routing and prefetching, also run B with each feature enabled individually.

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

## Next milestone

Milestone 3 will introduce a Python gateway and an optional early client
signal. The first experiment will test whether a worker can prepare a prefix
before demand and still handle late or cancelled hints correctly.
The [roadmap](PROJECT_CONTEXT.md#13-roadmap) covers routing, tensor validation
and optional GPU experiments.
