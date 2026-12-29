# KVCue

**Client-Driven KV Cache Prefetching and Cache-Aware Routing for Distributed LLM Serving**

KVCue explores whether a client can help a distributed inference service prepare
for an upcoming request. The client sends an early hint about a prompt prefix it
expects to reuse. The service can use that hint to prefetch key–value (KV) cache
blocks and choose a worker that already holds useful blocks.

## Research question

How much advance notice does a client need to give for prefetching to improve
time to first token beyond what cache-aware routing alone achieves? How does
that threshold change as hints become less accurate or workers get busier?

## Proposed first experiment

Replay the same request trace with the same model, worker pool, and cache budget
in four configurations.

| Configuration | Worker selection | Prefetch on client hint |
| --- | --- | --- |
| Baseline | Least loaded | No |
| Routing only | Cache locality and load | No |
| Prefetching only | Least loaded | Yes |
| KVCue | Cache locality and load | Yes |

Vary the time between hint and request, the fraction of correct hints, and
the request rate. Measure median and p95 time to first token from request
submission, throughput, and bytes prefetched but never used. Record hint
lead time separately so the cost of starting early stays visible.

**Status** — Research proposal. Implementation and measurements are pending.
