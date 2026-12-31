# Variant B · On-demand shared KV storage

The [runbook](shared-experiments.md#6-test-shared-storage) reproduces these experiments
on CPU. They test whether two simulated workers can share KV blocks and
what they pay to do so. Variant B ignores client hints. The
[client experiments](client-hints.md) turn them on under the same router.

## What changed from A

Both experiments start cold and replay the same open-loop [baseline](baseline.md)
trace. Both use the same local KV budget (128 MiB per simulated device),
two four-way tensor-parallel workers and the same [load-based router](../../configs/blis/load-only.yaml).
Different execution times can change subsequent worker choices.

B adds a 128 MiB CPU tier per worker and one 512 MiB shared filesystem.
The host tier stages transfers and can itself serve hits. This adds 768 MiB
in total. An A/B difference measures the whole offload configuration.
The separate host and shared token counts help interpret the result.

1. A worker looks for a local prefix. The BLIS offload connector checks
   host memory and the shared directory for missing blocks on demand.
2. BLIS schedules a copy when the connector finds a matching file. The
   Python store checks residency, identity and size again when the copy
   completes. A missing or invalid block stops the usable prefix there.
   The worker computes the rest.
3. After a successful host store, the connector can schedule a write to
   the shared tier. Blocks become visible only once that job finishes.
   An oversized write is rejected as a unit. Otherwise the directory
   evicts least-recently-used blocks until all new blocks fit. A duplicate
   retains its original writer and consumes no extra capacity.

The directory starts empty for every replay. Keys include the model, storage
root and BLIS file identity, which carries the layout, group and block hash.
The synthetic workload has a single public tenant. Version 2 traces isolate
private prefixes by client and allow shared groups explicitly. The directory holds block
metadata only. Numerical tensor validation and multi-tenant serving remain
outside this experiment.

## Evidence of cross-worker reuse

The [controlled trace](../../configs/traces/cross-worker.json) sends two
288-token prompts 500 ms apart. They share the first 256 tokens. In the
default B run, worker 0 published its first 18 blocks at 95.750 ms. Worker 1
then read 16 of those blocks after the second arrival. The storage event
attributes all 16 to worker 0. BLIS credited the second request with 256
disk tokens and computed the other 32. The two workers never share GPU memory.

| Condition | Second request’s shared tokens | Second TTFT |
| --- | ---: | ---: |
| A · Local | 0 | 47.609 ms |
| B · NVMe Gen4 | 256 | 44.444 ms |
| B · SATA SSD | 256 | 115.713 ms |
| B · 1 MiB shared budget | 0 | 49.609 ms |
| B · Offline store | 0 | 49.609 ms |
| B · Truncated read | 0 | 55.601 ms |

Both requests completed in each case. The offline mode rejects writes and
returns misses on lookup. The truncation test injects a short block during
read validation, after transfer time has elapsed. The worker falls back to
full prefill. The capacity test cannot fit even one 2.5 MiB block.

## Seed 42 results

All 1,000 requests completed in every row. The B replay reproduced the
normalized per-request results, transfer events and summary byte for byte.

| Run | GPU tokens reused | Host tokens reused | Shared tokens reused | Cross-worker read jobs | p95 TTFT | p99 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 165,280 | 0 | 0 | 0 | 79.989 ms | 89.548 ms |
| B · 512 MiB shared | 159,392 | 0 | 25,616 | 114 | 154.946 ms | 184.603 ms |
| B · 64 MiB shared | 164,704 | 0 | 624 | 3 | 99.567 ms | 115.945 ms |

In the default comparison, token reuse rose from 55.76% to 62.42% while p95
increased by 74.957 ms. Peak shared occupancy was 510 MiB with 7,777 block
evictions. The shared link scheduled 5,017.50 MiB of reads and 33,542.50 MiB
of writes. Higher reuse did not produce lower tail latency in this workload.
The [TTFT investigation](ttft-analysis.md) follows individual requests and
tests the effects of read bandwidth, arrival spacing and generation length
across five seeds.

## Audit a run

The [report](../../src/kvcue/experiments/reporting.py) displays the following
values from `summary.json` under `backend.shared`.

| Measurement | Interpretation |
| --- | --- |
| `host_tokens`, `disk_tokens` | Completed requests' native host and filesystem hits. Their sum must equal `metrics.reused_external_tokens` |
| `read_bytes`, `store_bytes` | Bytes scheduled for shared jobs observed at transfer completion, including unsuccessful attempts and duplicates |
| `loaded_bytes`, `published_bytes` | Bytes actually accepted by the host and newly published to the store, respectively |
| `cross_worker_reads`, `cross_worker_bytes` | Jobs containing at least one block published by another worker, and the bytes contributed by those other workers. One request may issue several jobs |
| `read_job_us`, `store_job_us` | Sum of simulated submission-to-completion intervals. Jobs can overlap. These totals cannot be added to TTFT |
| `peak_bytes`, `resident_bytes`, `evictions` | Maximum and final shared occupancy and total evicted blocks |

Inspect `raw/storage.jsonl` for the worker, request, submission and finish
times, counts, status and source workers of each job. See `raw/result.json`
for native request rows and tier attribution. The original `raw/scenario.yaml`
and `raw/load-only.yaml` are copied unchanged. B runs the derived
`raw/shared.yaml` with settings recorded in `raw/shared.json`. Its native
trace header uses `mode: converted` so BLIS takes offload settings from the
scenario. The request CSV remains identical to A.

## Simulator integration and limits

BLIS v0.26.3 shares [block files](https://github.com/inference-sim/inference-sim/blob/v0.26.3/cmd/engine_tier_storage.go)
across replicas. In a control using the stock binary, even a one-byte
filesystem returned a 256-token hit. The [build script](../../scripts/build_blis.py)
therefore applies a [small patch](../../scripts/blis/storage.patch) to a temporary
copy of the pinned simulator for B. It keeps A's executable untouched.

The patch connects the simulated filesystem to the [Python directory](../../src/kvcue/cache/shared.py)
over a private socket. It also accounts for all four shards on the shared
link. Each 16-token block occupies 655,360 bytes per shard and 2,621,440 bytes
across the worker. A 40 MiB read took 5.992 simulated ms in the controlled
Gen4 case. The [adapter](../../src/kvcue/adapters/blis_storage.py) rejects
incompatible block sizing. The timing model targets this colocated configuration.
Storage device coefficients are assumptions. The bytes describe shared storage
I/O on one virtual node. No cross-node network is modeled.

The patch modifies the engine driver, tier timing, vLLM tier binding and
filesystem callbacks of [BLIS v0.26.3](https://github.com/inference-sim/inference-sim/tree/v0.26.3).
The filesystem implementation derives from vLLM, copyright contributors to
the vLLM project. See the [upstream Apache 2.0 license](../../scripts/blis/LICENSE).
