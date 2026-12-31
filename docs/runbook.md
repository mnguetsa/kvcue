# Reproducing KVCue

## Start offline

Run these commands from the repository root with Make and Python 3.11+.
They use only the standard library. Choose a fresh `--out` directory
for each simulation to preserve earlier runs.

```sh
make results
make intent-sim ARGS="--out runs/example-intent"
make intent-sim ARGS="--sweep --out runs/example-sweep"
```

1. `make results` groups the [measured A100 trials](data/a100.csv)
   by study, workload and policy. It averages each latency statistic across
   seeds and sums counts. See [the findings](findings.md) for interpretation.
2. `make intent-sim` models five policies under two load patterns.
   Read `runs/example-intent/report.md` for the comparisons and
   `summary.json` for individual events. The CPU model uses
   [median hardware timings](../configs/serving/a100-timings.json).
3. `--sweep` tests 40 more schedules, varying seeds, load and arrival
   spacing. Inspect `runs/example-sweep/report.md` for wins, ties and
   losses. The model approximates a locality policy. Only the serving
   experiments run Dynamo.

## Choose an experiment

| Goal | Instructions |
| --- | --- |
| Understand the implementation | [Architecture](architecture.md) and `make help-all` |
| Inspect one trace or vary local load | [BLIS setup and worker-local experiments](simulation/runbook.md) |
| Trace a shared read, hint, routing decision or transfer | [Shared experiments](simulation/shared-experiments.md) |
| Vary capacity, prefix length, write policy or prefetch budget | [Parameter sweeps](simulation/parameter-sweeps.md) |
| Check tensors and routing without a GPU | [Serving components](serving/runbook.md#check-the-components-without-gpus) |
| Reproduce shared or private KV trials | [Serving setup and collection](serving/runbook.md) |
| Compare routing at submission with advance notice | [Scheduling controls](serving/intent-scheduling.md#reproduce) |

## Long-history probe

After [BLIS setup](simulation/runbook.md#1-set-up-once), run the local replay.

```sh
PYTHONPATH=src python3 scripts/study_long_history.py --out runs/history-local-new
```

For an approved [two-GPU private deployment](serving/runbook.md#worker-local-hardware-validation),
run the following command on the host after startup in place of `make private-study`.
Use fresh namespaces via `--seed` if repeating on the same deployment.
Stop the serving stack and copy the output directory back as usual.

```sh
PYTHONPATH=src python3 scripts/serving/history.py --out runs/history-new
```

Add `--report-only` to verify a saved directory offline. Read `report.md`.
These idle-worker probes are separate from the 58 load trials.

## Read the hardware data

Each CSV row identifies a `study`, `scenario`, `seed` and policy (`arm`).
Blank fields do not apply. Compare arms within the same study and scenario.

| Fields | Interpretation |
| --- | --- |
| `n`, `routed_A`, `routed_B` | Foreground requests and their destinations. A initially held the prefixes. |
| `mean_ms`, `p50_ms`, `p95_ms`, `p99_ms` | Arithmetic mean and nearest-rank percentiles from submission to first token, in milliseconds. `held_out_p95_ms` uses the cohort excluded from client hints. |
| `within_150_ms`, `full_hits` | Requests meeting the latency target and requests reusing at least the full prefix, counted independently. |
| `host_prefetches`, `host_prefetch_matches` | Completed host prefetch calls. A match also requires a key found, the same prefix and worker, completion before demand, a valid hint and a full hit. |
| `warmups`, `warmups_ready`, `timely_matches` | One-token requests sent, those finished by submission, and those timely with a full demand hit on the prepared worker. A match alone cannot establish causation. |
| `warmup_full_hits`, `total_prefill` | Warm-ups that already hit the prefix, and uncached prompt tokens across foreground, background and warm-up jobs. This token count excludes priming and host I/O cost. |
| `slow_full_hits_A` | Full hits on A taking over 150 ms. |
| `first_pass_hits`, `first_pass_A_in_slowest_five` | Full hits among the first 24 demands, and how many of the five slowest requests were in that pass and routed to A. |
| `later_p95_ms` | Exploratory p95 for the remaining 72 requests. |

### Rebuild from raw measurements

Raw traces are excluded from Git. If you have the original run tree,
`make private-report` and `make intent-report` verify those studies.
The [exporter](../scripts/serving/export_results.py) also reads
`runs/a100-local/gpu-paired` for the shared trials. To check the
published CSV without replacing it, run

```sh
PYTHONPATH=src python3 scripts/serving/export_results.py --out runs/rebuilt.csv
cmp docs/data/a100.csv runs/rebuilt.csv
```

## Test changes

Tests and linting use [uv](https://docs.astral.sh/uv/) and `uv.lock`.
If uv is missing, install it locally once.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install uv
```

Make detects `.venv/bin/uv` or uses `uv` on your path. The first test run
may download development dependencies.

| Command | What it checks |
| --- | --- |
| `make test-core` | Workload generation, adapter translation, validation and metrics without a BLIS binary |
| `make test` | Unit and integration tests. Run `make setup-blis`, `make setup-shared`, `make setup-transfer` and `make setup-policy` first |
| `make check` | Ruff formatting and lint checks, then the full test suite |
