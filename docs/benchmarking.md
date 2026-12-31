# Benchmarking guide

How much less time does a user wait after pressing Send? We measure **time
to first token (TTFT)** from the scheduled submission to the first generated
token, including queueing. Advance preparation can move work into the time
the user spends typing. It still consumes worker capacity.

A **long-history follow-up** shares at least **7,680 input tokens** with the
preceding turn, counted in complete 16-token blocks. A long first prompt
doesn't qualify. This reporting threshold is independent of KVCue's
[admission settings](configuration.md).

## A100 streaming tests

We ran **100 paired trials per vLLM version** with Qwen3-0.6B on two
NVIDIA A100 40 GB GPUs, one per version. Each pair repeated the same
follow-up after evicting its entire 7,680-token history before each run.
KVCue received a typing hint one second before Send in one run and no
hint in the other. At Send, a separate 512-token request began streaming
alongside the long follow-up. Both requests generated 16 tokens.

### Wait for the long follow-up

The clock starts at scheduled Send and stops at the first nonempty text
in the response stream. This excludes the one-second lead time. We kept
all 200 pairs, covering 400 long follow-ups and 400 concurrent requests.

| vLLM | Hint | Mean | p50 | p95 | p99 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.35 | None | 170.95 ms | 173.17 ms | 195.23 ms | 199.81 ms |
| 0.35 | Typing | 104.46 ms | 97.46 ms | 130.88 ms | 133.05 ms |
| 0.36 | None | 132.84 ms | 124.68 ms | 159.52 ms | 165.39 ms |
| 0.36 | Typing | 55.04 ms | 52.85 ms | 71.29 ms | 72.11 ms |

| vLLM | Mean reduction | 95% bootstrap interval | Pairs faster with a hint |
| --- | ---: | ---: | ---: |
| 0.35 | 38.9% | 36.7% to 41.0% | 100 of 100 |
| 0.36 | 58.6% | 57.5% to 59.6% | 100 of 100 |

The reduction is `100 × (1 − mean with hints / mean without hints)`
using unrounded means. Percentiles use nearest ranks. With 100 samples per
condition, p99 is sensitive to individual slow requests.

### What the comparison measures

- **Cache state.** Before each send cycle, unrelated prompts displaced
  the history from the 46,800-token GPU cache. We checked vLLM's computed
  prefill counter and per-request usage. Every unhinted follow-up reused
  zero tokens. Every hinted follow-up reused 7,680. Preparation moved the
  prefill earlier and added a one-token suffix to the warm-up request.
- **Admission.** Each hint contained only a handle and `typing`. Smart mode
  read vLLM KV events over a private ZeroMQ IPC socket on topic `kv`.
  The counters recorded 200 event-based estimates and zero heuristic checks.
  Each history had a fixed worker, idle when the hint arrived. Sustained
  load, abandoned hints and multi-worker routing need separate tests.
- **Ordering.** With seed 42, each group of four pairs balanced which
  condition went first and which concurrent request launched first.
  Both versions used the same histories and order. The confidence interval
  resamples the 25 groups with replacement 10,000 times and takes the
  2.5th and 97.5th percentiles. It describes variation within these runs.
- **Execution.** vLLM 0.35.0 used eager mode and 0.36.0 used compiled
  execution. Compare hints with the baseline in the same version. The
  experiment cannot isolate the effect of upgrading vLLM.

See the [paired measurements](https://github.com/mnguetsa/kvcue/blob/main/benchmarks/data/a100-stream.csv)
for the long and concurrent requests, or [repeat the benchmark](#run-100-paired-trials).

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

## Run 100 paired trials

Use the [staging setup](verification.md#start-two-workers) with one dedicated
worker per version. Run a fresh KVCue service for each worker. The example
below targets the first worker, with `LIVE_WORKER_PORT`, `LIVE_IPC_DIR` and
`VLLM_API_KEY` from that setup. Use the same model, 16-token blocks, 5 GiB
of KV memory and the private `kv` event topic. Run vLLM 0.35.0 with
`--enforce-eager` and 0.36.0 with compilation enabled to match these runs.
The benchmark intentionally evicts histories. Keep other traffic off the
worker so its prefill counters measure only the trial.

From the repository root with `kvcue[server]` installed, create a private
directory for the report. Choose a free port for the KVCue service.

```sh
umask 077
mkdir -p runs
out=$(mktemp -d runs/stream-XXXXXX)
export LIVE_SERVICE_PORT=8787
export KVCUE_APP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
cat > "$out/stream.toml" <<EOF
[settings]
mode = "smart"
allowed_hints = ["typing", "resume"]
[tenants]
demo = "KVCUE_APP_TOKEN"
[residency]
max_blocks_per_worker = 131072
[workers.default]
base_url = "http://127.0.0.1:$LIVE_WORKER_PORT"
model = "Qwen/Qwen3-0.6B"
api_key_env = "VLLM_API_KEY"
kv_events_endpoint = "ipc://$LIVE_IPC_DIR/w0.sock"
kv_events_topic = "kv"
EOF
kvcue check --cache-metrics --config "$out/stream.toml"
kvcue serve --port "$LIVE_SERVICE_PORT" --config "$out/stream.toml" &
cue_pid=$!
```

Wait for `/readyz` to return HTTP 200 on that service. Run the
[streaming probe](https://github.com/mnguetsa/kvcue/blob/main/tools/live_stream.py)
in the same shell. The default four-pair smoke test is separate.

```sh
python tools/live_stream.py --pairs 100 > "$out/trials.json" 2> "$out/progress.jsonl"
python tools/summarize_stream.py "$out/trials.json" --expect-pairs 100
kill -TERM "$cue_pid"
```

Each line of `progress.jsonl` records one follow-up and the simultaneous
short request. The summary requires all 100 pairs and a successful run.
If the checks fail, inspect the saved trials for missed admissions, cache
hits and unexpected prefill work. Keep failed attempts separate. When
using a second worker, change the worker port, socket and service port
together. Stop your staging workers when finished.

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
