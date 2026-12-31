# KVCue

**Selective KV cache prefetching for long-context LLM conversations**

When a user returns to a long conversation, the worker may have evicted
the cached history. KVCue uses a typing or resume event to prepare that
history before the next message arrives. The draft stays on the client.

[Run the quickstart](quickstart.md){ .md-button .md-button--primary }
[Explore the architecture](architecture.md){ .md-button }

## Where the time goes

A worker must process any missing prefix before generating the first token.
With enough notice, an idle worker can do that work while the user types.

![A100 measurements for a fully evicted 7,680-token history. After Send the mean wait was 191 ms without a hint and 75 ms with a hint.](assets/timing.svg)

In [six paired A100 tests](benchmarking.md#controlled-a100-tests), the average
wait fell from **191 ms to 75 ms**. The tests used idle workers and fully evicted
histories. A short prompt or an already cached history leaves less work to
move earlier.

## Choose a starting point

| Your goal | Start here |
| --- | --- |
| See a hint decision without a GPU | [Installation](installation.md) and [Quickstart](quickstart.md) |
| Connect an existing chat application | [Frontend and gateway recipes](recipes.md) |
| Send only a handle and a typing event | [Default heuristic](automatic-residency.md#default-heuristic) and [optional KV events](automatic-residency.md#enable-kv-events) |
| Embed KVCue in a Python gateway | [Python SDK](sdk.md) |
| Call KVCue from another service | [HTTP API](api.md) |
| Tune when a hint should be accepted | [Configuration](configuration.md) and [CLI](cli.md) |
| Connect multiple vLLM workers | [Multi-worker deployment](multi-worker.md) |
| Prepare for a production rollout | [Verify a worker](verification.md), [deploy](deployment.md) and [monitor](monitoring.md) |
| Evaluate the evidence | [Benchmarking guide](benchmarking.md) |

## Start in shadow mode

The generated configuration records which requests would qualify. KVCue
checks load on the selected vLLM worker but sends no generation request.
Enable smart mode only after checking prefix reuse, isolation and capacity
with your workload. The current [release candidate](https://github.com/mnguetsa/kvcue)
keeps histories and decisions in memory for one controller process.

Use the [troubleshooting guide](troubleshooting.md) for a missing hint or
cache hit, or read the [FAQ](faq.md) for the deployment trade-offs.
