# Milestone 7.3 · Offline scale and hardware sensitivity

**Question.** How much do local prefix reuse, hardware and replica count
change latency on the [serving schedules](shared-hardware.md)? This experiment
uses [NVIDIA AISim 0.15.0](https://github.com/ai-dynamo/aisim/tree/v0.15.0)
to run [DynoSim-style offline replay](https://docs.nvidia.com/dynamo/knowledge-base/concepts/simulation/overview)
on a CPU. It has no client hints, shared KV store, LMCache or peer fetch.
Only a serving experiment can measure a benefit from client prefetching.

## Reproduce the study

Run from the repository root with `uv` installed. These targets build
an isolated Python environment and run the round-robin control.

```bash
make setup-dynosim
make dynosim-study ARGS="--stack engine --out runs/dynosim --requests 160 --seeds 67 68 69"
```

[NVIDIA ships wheels](https://github.com/ai-dynamo/aisim/blob/v0.15.0/docs/getting-started/installation.md)
for Apple Silicon and Linux. For a direct install on Apple Silicon
with Python 3.13, the equivalent commands are below.

```bash
python3 -m venv .tools/aisim-env
.tools/aisim-env/bin/python -m pip install 'https://pypi.nvidia.com/aisim/aisim-0.15.0-cp311-abi3-macosx_11_0_arm64.whl#sha256=234e74f6528d7877220ac0ef8fac28562ca8eff358161ceacb13560b20048bd5'
export AISIM_DATA_CACHE="$PWD/.tools/aisim-data"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .tools/aisim-env/bin/aisim data fetch --category model-config --model Qwen/Qwen3-0.6B
PYTHONPATH=src .tools/aisim-env/bin/python scripts/serving/dynosim.py \
  --stack engine --out runs/dynosim --requests 160 --seeds 67 68 69
```

Setup needs internet access to install the wheel and cache the small model
metadata files. Replay enforces offline mode and checks the metadata pin
against the serving revision `c1899de289a04d12100db370d81485cdf75e47ca`.
It uses no weights or downloaded operation tables. Always use a new
output directory. A short check can use `--requests 4 --seeds 67`.

The `engine` stack uses [round-robin placement](https://github.com/ai-dynamo/aisim/blob/v0.15.0/docs/replay/README.md).
On Linux with AISim 0.15.0, `ai-dynamo==1.8.0` and
`ai-dynamo-runtime==1.8.0` in the same interpreter, use the
[Dynamo runner](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/components/src/dynamo/replay/simulation.py)
and its [KV router placement hook](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/components/src/dynamo/replay/tests/test_simulation_integration.py).
Point `AISIM_DATA_CACHE` at the same model cache inside the environment.

```bash
PYTHONPATH=src python3 scripts/serving/dynosim.py \
  --stack dynamo --out runs/dynosim-dynamo --requests 160 --seeds 67 68 69
```

## What is held constant

- **Timing.** The default `--timing sol` uses AISim's
  [analytical speed-of-light operation model](https://github.com/ai-dynamo/aisim/blob/v0.15.0/docs/perf-model/support-matrix.md)
  with the [H100 SXM](https://github.com/ai-dynamo/aisim/blob/v0.15.0/python/aisim/src/aisim_core/systems/h100_sxm.yaml)
  and [H200 SXM](https://github.com/ai-dynamo/aisim/blob/v0.15.0/python/aisim/src/aisim_core/systems/h200_sxm.yaml)
  specifications. The model uses peak compute and memory bandwidth.
  These idealized times exclude real launch, network and serving delays.
  Automatic fallback is disabled. The engine returns the estimator,
  database mode and version used in each cell. Dynamo 1.8 omits this
  provenance. For each profile, seed and schedule the driver also runs
  one worker with the engine, checks its provenance and requires the same
  TTFT and first-admission reuse on all requests before scaling up.
  It reports end-to-end timing differences separately.
  This check cannot independently verify every multi-worker timing call.
  `--timing fixed` is a separate diagnostic with 15 ms per
  prefill pass, 2 ms per decode pass and 8,192 KV blocks per worker.
  It has one placeholder device and yields no hardware comparison.
- **Deployment.** Each simulated worker has a single device, aggregated
  vLLM 0.32.0 scheduling, 8,192 context tokens and a local prefix cache.
  A run uses one, two or four workers with fixed placement policy.
- **Inputs.** Each schedule and seed produce one
  [Mooncake trace](https://github.com/ai-dynamo/aisim/blob/v0.15.0/docs/replay/workloads.md#mooncake-and-mooncake-delta-jsonl).
  Each distinct tuple of 16 synthetic token IDs gets a unique integer.
  Equal tuples share that integer across all clients, preserving exact
  block equality. One session ID per request prevents turn dependencies.
  The replay checks arrivals, lengths, worker IDs and completion for every
  scheduled row. Each foreground prompt has 512 shared prefix tokens,
  16 unique suffix tokens and eight output tokens.
- **Placement.** The priming requests arrive together at virtual time zero.
  Two seconds later the original demand and pressure clocks start.
  Priming must finish before this point. Unlike the GPU experiment, the
  router places all requests, including priming and pressure. The
  `busy-owner` schedule tests synchronized load across available workers.
  It cannot establish that one designated owner queued while another
  worker was idle.

## Round-robin results

The Apple Silicon CPU replay completed all 36 cells with 160 foreground
requests per cell. A repeat on macOS and a Linux ARM64 run produced
identical per-cell metrics and paired deltas. Values are median per-seed
p95 TTFT in milliseconds for seeds 67, 68 and 69.
Each seed produced the same p95 at the displayed
precision. These are simulated latencies.

| Schedule | GPU profile | 1 worker | 2 workers | 4 workers |
|---|---|---:|---:|---:|
| Cross-client | H100 SXM | 0.4145 | 0.3853 | 0.7718 |
| Cross-client | H200 SXM | 0.2893 | 0.2689 | 0.6807 |
| Busy-owner | H100 SXM | 2.1443 | 1.1188 | 0.6619 |
| Busy-owner | H200 SXM | 1.9184 | 0.9917 | 0.5439 |

**Why four workers hurt cross-client p95.** Round robin spreads requests
across independent caches. All 160 requests hit the primed prefix with
one worker. With two, 152 hit and eight miss. The nearest-rank p95 is
the 152nd request after sorting by TTFT, so it still lands on a hit.
Four workers produced 22, 23 and 20 misses respectively. The same
percentile now lands on a miss. Median H100 TTFT stayed at 0.3853 ms
for both two and four workers. Local reuse fell from 92.12% to a median
83.64% of prompt tokens.

**Why the busy schedule behaves differently.** The 16 groups are tied
to eight clients. Round robin with one, two or four replicas kept each
client aligned with its priming worker. Every foreground request reused
512 of 528 tokens. The slowest 20 arrived at the same timestamps as
12-request pressure bursts. Additional replicas split those bursts across
more workers. This alignment depends on the chosen group counts and
arrival order. Different scheduling could change the result.

## Dynamo KV-aware routing

The Linux ARM64 run with Dynamo 1.8.0 completed all 36 cells and 8,568
requests including priming and pressure. All trace checksums matched
the Linux engine control. The table shows median per-seed p95 TTFT in
milliseconds under KV-aware placement.

| Schedule | GPU profile | 1 worker | 2 workers | 4 workers |
|---|---|---:|---:|---:|
| Cross-client | H100 SXM | 0.4145 | 0.3853 | 0.4145 |
| Cross-client | H200 SXM | 0.2893 | 0.2689 | 0.2893 |
| Busy-owner | H100 SXM | 2.1443 | 1.1188 | 0.6619 |
| Busy-owner | H200 SXM | 1.9184 | 0.9917 | 0.5439 |

With four replicas, the cross-client schedule produced six, two and
three misses. Median local reuse reached 95.15%. That moved p95 back
into the cache-hit population. The remaining misses kept median p99 at
0.7718 ms on H100 and 0.6807 ms on H200. On the busy schedule, p95
remained the same across stacks despite one or two misses per seed at
two replicas.

**Decode timing differs across runtimes.** With one worker both runners
agreed on TTFT and reused tokens for every request. Dynamo's
[timing adapter](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/lib/mocker/src/engine_adapter.rs#L298-L328)
[enforces a 1 ms minimum per nonempty decode step](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/lib/mocker/src/common/perf_model.rs#L327-L355).
The standalone engine allowed shorter steps. Across single-worker
foreground requests Dynamo took 3.8009–4.2424 ms longer end to end on
H100 and 4.7673–5.0754 ms longer on H200. Differences across these
two stacks combine runtime and placement effects. A longer decode can
also affect the next request's queue.

## Read the artifacts

- `study.json` identifies versions, workload settings and seeds.
  Each scenario and seed keeps `schedule.json` and the translated
  `mooncake.jsonl`. Check the trace SHA-256 values before pairing runs.
- Each cell saves its input `config.json`, the native aggregate
  `prediction.json` and per-request `requests.jsonl`. The aggregate
  includes priming and pressure. Join by `session_id` and filter
  `demand-` when reproducing foreground results. Dynamo's deterministic
  [trace replay](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/components/src/dynamo/replay/simulation.py)
  uses [one-based ordinal UUIDs](https://github.com/ai-dynamo/aisim/blob/v0.15.0/crates/core/src/replay/loadgen/driver.rs#L2780-L2801)
  and drops the original session label.
  The driver restores the label from the corresponding trace line and
  rejects duplicate, out-of-range or missing ordinals. Single-worker
  Dynamo runs save the matching engine records in `engine-control.json`.
- `report.md` and `summary.json` cover foreground demand only.
  [TTFT](https://github.com/ai-dynamo/aisim/blob/v0.15.0/docs/getting-started/understand-results.md)
  runs from scheduled arrival to the first simulated token. Local reuse
  divides first-admission reused tokens by all prompt tokens. Demand/s
  divides completions by elapsed time from the first foreground arrival
  to the last foreground completion. The roughly 20 requests/s offered
  load limits this rate, so it cannot reveal peak system capacity.
  Comparisons take candidate minus baseline within each seed before
  computing the median. Three synthetic seeds give limited evidence
  about other workloads.
