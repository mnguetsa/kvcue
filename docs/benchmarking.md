# Benchmarking guide

How much less time does a user wait after pressing Send? We measure **time
to first token (TTFT)** from the scheduled submission to the first generated
token, including queueing. Advance preparation can move work into the time
the user spends typing. It still consumes worker capacity.

## A100 streaming tests

We tested five fully evicted history lengths on two NVIDIA A100 40 GB
GPUs running Qwen3-0.6B, one worker per vLLM version. For each length
and version, we replayed **100 matched synthetic histories**. Each
condition used the same history and two new tokens. A separate 512-token
request started at Send. Both requests streamed 16 output tokens.

### Average wait after Send

The clock runs from scheduled Send to the first nonempty text in the
stream. A typing hint arrived one second before Send. That second is
outside the reported wait. The control had the same delay without a hint.

- **Default smart** requires at least 4,096 history tokens and 4,096
  missing tokens. It skipped all 600 hints below that threshold. Those
  times measure a real skipped hint, so they can differ from the control.
- **Tuned smart** used the same smart mode with [`min_history_tokens`
  and `min_missing_tokens`](configuration.md) both set to 512. The load,
  timing and missing-fraction checks stayed the same. We tested this
  configuration only at 512, 1,024 and 2,048 tokens. Each history had
  one shared no-hint run, one default run and one tuned run.
- **Reduction** compares the policy that prepared the history with
  the no-hint run. This means tuned smart for the first three lengths
  and default smart for the last two. A dash means no tuned run. Negative
  reductions mean a longer wait.

| Tokens | vLLM | No hint | Default smart | Tuned smart | Reduction |
| ---: | --- | ---: | ---: | ---: | ---: |
| 512 | 0.35 | 88.9 ms | 92.2 ms | 99.5 ms | **-11.9%** |
| 512 | 0.36 | 44.1 ms | 42.1 ms | 50.4 ms | **-14.4%** |
| 1,024 | 0.35 | 91.1 ms | 90.6 ms | 98.1 ms | **-7.7%** |
| 1,024 | 0.36 | 44.4 ms | 45.8 ms | 52.6 ms | **-18.4%** |
| 2,048 | 0.35 | 127.0 ms | 125.5 ms | 104.6 ms | **17.6%** |
| 2,048 | 0.36 | 60.4 ms | 59.7 ms | 50.7 ms | **16.0%** |
| 4,096 | 0.35 | 148.0 ms | 103.3 ms | — | **30.2%** |
| 4,096 | 0.36 | 89.9 ms | 52.5 ms | — | **41.7%** |
| 7,680 | 0.35 | 156.2 ms | 101.5 ms | — | **35.0%** |
| 7,680 | 0.36 | 126.5 ms | 51.5 ms | — | **59.3%** |

At 512 and 1,024 tokens, prefetching **increased the mean wait** on
both versions despite full cache hits. At 2,048 tokens it cut the mean
by **16.0% to 17.6%**. That was the shortest length we tested with a
benefit. It does not establish an optimal threshold. Try 2,048 in
[shadow mode](configuration.md) on your own traffic before lowering the
defaults. The strongest result was at 7,680 tokens on vLLM 0.36, where
all 100 prepared follow-ups were faster.

### Variation across trials

The interval estimates the reduction in mean wait. The last three
columns show milliseconds **without a hint → with prefetching**.
“Faster” counts the histories where prefetching reduced the wait.

| Tokens | vLLM | 95% interval | Faster out of 100 | p50 | p95 | p99 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.35 | -17.7% to -7.0% | 32 | 89.0 → 91.8 | 122.3 → 124.9 | 123.8 → 126.8 |
| 512 | 0.36 | -20.9% to -7.7% | 31 | 40.2 → 54.7 | 69.5 → 61.1 | 72.0 → 63.9 |
| 1,024 | 0.35 | -12.9% to -3.4% | 28 | 90.8 → 91.9 | 121.8 → 125.0 | 124.1 → 126.8 |
| 1,024 | 0.36 | -26.2% to -11.4% | 22 | 40.2 → 55.7 | 71.9 → 62.1 | 74.1 → 64.0 |
| 2,048 | 0.35 | 15.4% to 19.6% | 88 | 124.3 → 95.0 | 149.6 → 125.3 | 151.8 → 127.5 |
| 2,048 | 0.36 | 10.8% to 20.7% | 71 | 58.6 → 49.1 | 89.1 → 61.8 | 90.2 → 63.6 |
| 4,096 | 0.35 | 28.4% to 31.9% | 93 | 149.3 → 99.4 | 172.4 → 127.4 | 176.6 → 130.5 |
| 4,096 | 0.36 | 39.1% to 44.0% | 100 | 93.4 → 50.1 | 114.6 → 64.7 | 116.2 → 65.4 |
| 7,680 | 0.35 | 33.4% to 36.7% | 100 | 151.4 → 96.7 | 191.2 → 127.9 | 195.1 → 131.2 |
| 7,680 | 0.36 | 57.8% to 60.6% | 100 | 123.0 → 50.8 | 142.2 → 65.7 | 156.1 → 66.7 |

We calculate `100 × (1 − mean with prefetching / mean without hints)`
before rounding. Percentiles use nearest ranks. With 100 observations per
condition, p99 is sensitive to individual slow requests.

### What the comparison measures

- **Cache reuse.** Before each condition, unrelated prompts displaced
  the history from a 46,800-token GPU cache. We checked per-request
  usage and the worker's prefill counter. All 1,000 prepared follow-ups
  reused the full history. All 1,000 controls, 600 skipped hints and
  2,600 concurrent requests reused zero tokens. Preparation moved work
  earlier and added a one-token suffix to each warm-up.
- **Admission.** Each hint contained only a handle and `typing`. Short
  histories failed the default length check before a cache lookup.
  The other 1,000 hints used [vLLM KV events](automatic-residency.md#enable-kv-events)
  over private ZeroMQ IPC sockets on topic `kv`. We recorded zero
  heuristic checks. Each history was pinned to a worker that was idle
  at hint time. These tests used direct vLLM without Dynamo or LMCache.
- **Trial order.** Seed 42 generated the same token sequences and order
  for both workers. Shorter histories used prefixes of the longer ones.
  Blocks of four balanced the order of each pair of conditions and
  which stream launched first. The 95% bootstrap intervals resample
  25 whole blocks with replacement 10,000 times (seed 617). They describe
  variation within these runs.
- **Scope.** vLLM 0.35.0 ran in eager mode and 0.36.0 used compiled
  execution. Compare each row with its own baseline. This setup cannot
  isolate a version upgrade or predict savings under sustained load,
  with abandoned drafts, or with automatic worker selection.

See the [matched measurements](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/data/a100-stream.csv)
or [recalculate the tables and repeat the experiment](#repeat-the-history-length-sweep).

## Qwen conversation replay

For this replay, a **long-history follow-up** shares at least **7,680
input tokens** with the preceding turn, counted in complete 16-token
blocks. A long first prompt doesn't qualify. This reporting threshold
is independent of KVCue's [admission settings](configuration.md).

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

![Earlier A100 measurements for a fully evicted 7,680-token history. After Send the mean wait was 191 ms without a hint and 75 ms with a hint.](assets/timing.svg)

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

## Repeat the history-length sweep

### Recalculate the published tables

With KVCue installed in a [repository checkout](installation.md#install-from-a-checkout),
run this command from the project root. It reads the published timings
and cache hits without contacting a worker or using a GPU.

```sh
python tools/report_sweep.py --from-csv benchmarks/data/a100-stream.csv --details
```

### Collect new measurements

Use the [staging setup](verification.md#start-two-workers) with a dedicated
vLLM worker for each version, 5 GiB of KV memory, 16-token blocks and a
private `kv` event socket per worker. For the published configuration,
run vLLM 0.35.0 with `--enforce-eager` on GPU 0 and 0.36.0 with compilation
enabled on GPU 1. Use separate vLLM installations. Each worker needs
the same Qwen3-0.6B model, `--enable-prefix-caching`,
`--enable-prompt-tokens-details` and access to `VLLM_API_KEY`.

!!! warning "Use isolated staging workers"
    The probe evicts cached data before every measurement and checks
    worker-wide counters. Other traffic can invalidate a run.

With `kvcue[server]` installed in the client environment, run these
commands in Bash from the repository root. Set `LIVE_IPC_DIR` to the
private socket directory and supply the worker key in `VLLM_API_KEY`.
The example uses ports 8000 and 8001. Match each socket to its own port.

```sh
umask 077
mkdir -p runs
out=$(mktemp -d runs/history-XXXXXX)
LIVE_WORKER_PORT=8000 python tools/live_sweep.py --staging \
  --socket "$LIVE_IPC_DIR/w0.sock" --out "$out/v35" &
first=$!
LIVE_WORKER_PORT=8001 python tools/live_sweep.py --staging \
  --socket "$LIVE_IPC_DIR/w1.sock" --out "$out/v36" &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
test "$status" -eq 0
```

The [runner](https://github.com/mnguetsa/kvcue/blob/main/tools/live_sweep.py)
records each worker's `/version` in `worker.json` and starts fresh loopback
services with temporary credentials. It runs 100 matched histories at
each length and closes the services after each group.
Use `--lengths 512 4096 --pairs 4` for a shorter check in a separate
directory. Each `.jsonl` file records progress. Each `.json` report
retains the timings, admission decisions, hit counts and prefill deltas.
Check for failed groups before publishing. Stop the workers and release
the staging host once the reports are saved.

To inspect one history length, then reproduce the README table and
[CSV](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/data/a100-stream.csv)
from the two full runs, use the same output directory.

```sh
python tools/summarize_stream.py "$out/v36/512.json" --expect-pairs 100
python tools/report_sweep.py --v35 "$out/v35" --v36 "$out/v36" \
  --csv "$out/a100-stream.csv" --details
```

The two short-history comparisons share one `no_hint` measurement per
history. The CSV stores it once. Empty tuned cells mean only default smart
mode was tested at that length.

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

The streaming tests use KV events on a pinned worker. The latency effect
of the default heuristic and automatic worker selection remains unmeasured.
Compare them separately against the same no-hint traffic. [Verify prefix reuse](verification.md)
on a staging worker, then compare the same traffic with hints disabled and
with smart mode enabled. Track [latency and worker load](monitoring.md),
including p95 for unhinted requests, throughput and GPU time. Count skipped
and mistimed hints when deciding whether to [expand a rollout](deployment.md).
