# KVCue

**Client-Driven KV Cache Prefetching and Cache-Aware Routing for Distributed LLM Serving**

When someone starts typing a follow-up, can the server use that advance
notice to prepare the conversation’s key–value (KV) cache and respond faster?

**We found no consistent reduction in time to first token from client hints
once the scheduler could avoid a busy worker.** In one experiment, hints
raised the full prefix hit rate from 76% to 99% while making p95 latency
44% worse. In another, prefetch helped a shared cache, but a simpler
local cache still served requests faster.

**An exception emerged after eviction.** In [six paired A100 probes](docs/findings.md#4-what-if-a-long-history-was-evicted),
preparing a missing 7,680-token history on an idle worker cut mean
wait from 190.81 to 75.35 ms. One second of notice was sufficient.

[Read the findings](docs/findings.md) · [Inspect 58 load trials](docs/data/a100.csv) · [Reproduce the experiments](docs/runbook.md)

## What made the difference?

In the two-A100 scheduling experiment, one worker held the prefixes and had
a long queue. Eight clients sent requests to a pair of vLLM workers
with private LMCache pools. Each row covers three runs of 96 requests.

| How the worker was chosen | Mean p95 time to first token | Requests within 150 ms |
| --- | ---: | ---: |
| Dynamo KV router | 1,183.44 ms | 265 / 288 |
| KVCue at submission, no hints | **106.77 ms** | **288 / 288** |
| KVCue with advance notice | 108.07 ms | 288 / 288 |
| KVCue with advance notice and selective prefetch | 110.99 ms | 288 / 288 |

All three KVCue policies chose the same worker on every request.
So would a rule that picked the worker with fewer outstanding jobs
given the same observations. Five early requests per run drove the
large p95 gap. [The analysis](docs/findings.md#what-drove-the-routing-result)
shows what changed after the first pass through the prefixes.

## Explore the results

From the repository root with Python 3.11+ and Make, run the following
commands offline. The first reads the hardware measurements. The second
runs a small CPU model calibrated from a separate A100 study.

```sh
make results
make intent-sim ARGS="--out runs/example-intent"
```

Choose a fresh output directory for each simulation.

This is a research repository. The results are exploratory and apply to
the tested workloads. The [runbook](docs/runbook.md) links the detailed
studies, setup instructions and tests. The [architecture guide](docs/architecture.md)
maps the Python implementation and simulator adapters.
