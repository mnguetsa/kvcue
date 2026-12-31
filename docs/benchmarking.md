# Benchmarking guide

How much less time does a user wait after pressing Send? We measure **time
to first token (TTFT)** from the scheduled submission to the first generated
token, including queueing. Advance preparation can move work into the time
the user spends typing. It still consumes worker capacity.

A **long-history follow-up** shares at least **7,680 input tokens** with the
preceding turn, counted in complete 16-token blocks. A long first prompt
doesn't qualify. This reporting threshold is independent of KVCue's
[admission settings](configuration.md).

## Qwen conversation replay

The CPU simulator replayed two hours of
[Alibaba Qwen Trace A](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)
in arrival order. Keeping the full stream preserves queueing and cache
pressure. Only **1,419 qualifying follow-ups across 675 conversations**
contribute to these results, including turns that received no hint.

| Follow-ups | Mean TTFT without hints | With selective prefetching | Mean reduction | p95 reduction |
| --- | ---: | ---: | ---: | ---: |
| All long histories | 349.90 ms | 311.82 ms | **11.0%** | 1.83% |
| Fully evicted subset | 539.10 ms | 428.00 ms | **21.0%** | 0.64% |

The **fully evicted** subset includes turns whose parent had finished by
submission and whose worker reused zero tokens in the no-hint run. This
selected 465–488 follow-ups per run, about 478 on average. Each policy
scored the same requests within a run, even when preparation failed or
arrived late.

The mean improved more than the **p95**, the wait at the 95th percentile.
Across [ten paired runs](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/data/qwen-long.csv),
the 95% bootstrap interval for the p95 reduction was 0.69% to 3.42% for
all long histories and 0% to 1.67% for the evicted subset. The latter is
consistent with no change. These intervals reflect variation across seeds
on one trace. Other workloads may behave differently.

### What the simulation models

The trace provides timestamps, conversation links, token counts and block
hashes. The [workload generator](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/trace_workload.py)
assigns conversations to 100 synthetic clients. It assumes one second of
notice, 90% hint accuracy and 10% abandoned starts. Every seventh request
has no linked hint.

The [simulator](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/trace_replay.py)
keeps each conversation on one of 16 workers. Each worker has eight
first-come, first-served slots and a private cache of 225,280 tokens.
Service times and eviction are modeled. The report compares four policies.

| Policy | When it prepares a prefix |
| --- | --- |
| `off` | Never. Ordinary requests can still reuse cached blocks. |
| `always` | On every hint for a completed, current history. |
| `selective` | With at least 4,096 missing tokens and room to reserve one slot for demand. Each worker and client can have one warm-up in flight. |
| `timer` | After 110 seconds from submission if the history is still current and passes the selective checks. |

## Controlled A100 tests

Two idle A100 40 GB workers ran Qwen3-0.6B with vLLM and a private LMCache
host cache per worker. The [experiment driver](https://github.com/mnguetsa/kvcue/blob/a1d5f038d125d672a3607962c8acb178a7b382d0/scripts/serving/history.py#L26-L114)
sent the same synthetic follow-up to both workers through NVIDIA Dynamo
with explicit worker selection and a common submission deadline. We
alternated which worker received the hint.

| 7,680-token history | Pairs | Mean TTFT without preparation | With preparation | Mean reduction |
| --- | ---: | ---: | ---: | ---: |
| Evicted from GPU and host | 6 | 190.81 ms | 75.35 ms | **60.5%** |
| Already resident | 2 | 80.14 ms | 75.92 ms | 5.3% |

In all six fully evicted pairs, LMCache restored zero tokens. The worker
recomputed the prefix in advance and the follow-up reused all 7,680 tokens
on the GPU. Preparation took 177–187 ms and finished before submission
with 1, 3 or 10 seconds of notice. The user saved **115 ms** on average.

Two resident pairs provide too little evidence to establish a benefit.
The [hardware measurements](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/data/history.csv)
also include two partial host restores, excluded from both rows. A busy
worker may delay unrelated requests while preparing a prefix.

## Reproduce the CPU report

Run these commands from a [repository checkout](development.md) with
Make and Python 3.11 or newer. The first run downloads roughly 56 MB to
`.tools/traces/qwen-a.jsonl`. The [fetch script](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/fetch_qwen_trace.py)
checks the pinned file size, SHA-256 digest and row count before replay.
The simulation runs without a GPU, model download or KVCue service.

For a quick check, run one seed without sensitivity tests.

```sh
make trace ARGS="--quick --out runs/quick"
```

For the full study, run paired seeds 170–179 and vary one setting at a
time over three seeds. Choose a fresh `--out` directory for each new run.
The default is `runs/qwen`.

```sh
make trace
```

| Output under `runs/qwen/` | How to use it |
| --- | --- |
| `report.md` | Read the long-history comparisons, latency percentiles and sensitivity tests. |
| `qwen-long.csv` | Inspect each seed's paired means and p95 values for `long` and `long_evicted`. |
| `summary.json` | Keep the simulation settings and diagnostics to regenerate both files. |

The [report generator](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/study_trace.py)
computes `100 × (selective / off − 1)` for each seed and then averages
the changes. Negative values mean shorter waits. The tables above express
savings as positive reductions. Dividing the displayed means can give a
slightly different percentage.

To regenerate the Markdown and CSV offline from an existing `summary.json`,
point `--out` at its directory. This skips the download and simulation.

```sh
make trace ARGS="--report-only --out runs/qwen"
```

## Test your deployment

These experiments informed KVCue's admission policy. They used modeled
cache state or controlled worker assignments. Neither the default heuristic
nor KV event selection has a measured latency improvement yet. Compare
them separately against the same no-hint traffic. [Verify prefix reuse](verification.md)
on a staging worker, then compare the same traffic with hints disabled and
with smart mode enabled. Track [latency and worker load](monitoring.md),
including p95 for unhinted requests, throughput and GPU time. Count skipped
and mistimed hints when deciding whether to [expand a rollout](deployment.md).
