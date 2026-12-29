# KVCue

**Client-Driven KV Cache Prefetching and Cache-Aware Routing for Distributed LLM Serving**

While a user types a follow-up message, a chat client can signal which
conversation is about to resume. KVCue explores whether a serving system can
use that time to load the conversation’s key–value (KV) cache onto a worker
before the user presses Send.

**KVCue is in the design stage.** The [project context](PROJECT_CONTEXT.md)
documents the proposed architecture and experiments. The first prototype will
run without a GPU. No implementation or benchmark results are available yet.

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
2. **Prepare a worker.** The gateway checks authorization, cache locations,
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

## First milestone

Build a reproducible simulation of variant A with at least two workers, request
queues, and bounded local caches. Replaying a seeded trace should reproduce the
same routing decisions, evictions, TTFT, and prefill counts.

The [roadmap](PROJECT_CONTEXT.md#13-roadmap) adds shared storage, client hints,
and cache-aware routing in stages. A later CPU experiment will check whether
restoring real KV tensors preserves model output. GPU validation is optional.
