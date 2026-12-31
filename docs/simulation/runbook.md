# BLIS setup and worker-local experiments

Run commands from the repository root. Start with [setup](#1-set-up-once)
and [a smoke test](#2-run-a-smoke-test). The [main runbook](../runbook.md)
indexes the other experiments.

## 1. Set up once

The simulator uses Python 3.11+ and Make. BLIS runs on the CPU. You can leave
Docker, vLLM, LMCache and inference servers off. No GPU or model download
is needed.

```sh
python3 --version
make help
```

Choose one way to get BLIS.

**Build from source.** With Git, [Go 1.27.4](https://go.dev/dl/) and network
access available, run the following commands. Allow a few GB for the Go
toolchain, modules and build cache.

```sh
git --version
go version
make setup-blis
```

Make sets `PYTHONPATH` to `src/` and runs
[`scripts/build_blis.py`](../../scripts/build_blis.py). The script fetches
BLIS v0.26.3 into a temporary directory, checks the commit, compiles the
executable and verifies its version before installing it at `.tools/blis`.
Expect `Verified BLIS v0.26.3+e87bb709…`. Running the target again checks
the existing binary. Go is only needed for the build.

**Use an existing build.** If the pinned executable lives elsewhere, skip
`make setup-blis` and set its path in each new terminal. Replace the example
path with yours.

```sh
export KVCUE_BLIS="/absolute/path/to/blis"
"$KVCUE_BLIS" version --json
```

## 2. Run a smoke test

```sh
make baseline ARGS="--requests 10"
```

Look for two workers, 10/10 requests completed and zero external tokens.
Without `--out`, KVCue prints the report and removes the temporary files.

### Read the report

Start with the completion count. A slow request that timed out drops out
of the latency and token calculations. The outcome counts keep it visible.

| Section | How to read the 10-request example |
| --- | --- |
| Setup | Each of two simulated workers has 203 blocks of 16 token slots. The 128 MiB KV budget applies per simulated device |
| Time to first token | Rank 5 of 10 gives a p50 of 56.869 ms. Both p95 and p99 select rank 10, the longest wait (83.021 ms). Ten requests are too few to characterize the tail |
| Completed requests by worker | The two workers completed 4 and 6 requests. The router considers current load, so the final split can be uneven |
| KV cache reuse | 3 of 10 completed requests had a hit (30%). Those hits reused 768 of 2,938 prompt tokens (26.14%). The two percentages have different denominators |
| Repeated prefixes | All three repeated prefixes saw reuse. No request in this run qualifies as a possible cross-worker miss |
| Requests in arrival order | For runs of up to 10 requests, match the group and worker columns to see where a prefix recurs. Local and external counts are reused tokens |

A **possible cross-worker miss** is a completed request with zero local
and external reuse when a different worker had already finished a request
with the same nonempty prefix group by the time this one arrived. Each miss
counts once. Check the example IDs against `results.jsonl` and `trace.json`.
The trace cannot establish whether the other worker still had the blocks
or whether rerouting would have reduced the wait.

For scripts, `make baseline FORMAT=json ARGS="--requests 10"` prints the
original JSON summary. Both formats save the same files with `--out`.

### What runs behind the command

1. [Make](../../Makefile) runs `python3 -m kvcue.cli` with the arguments in
   `ARGS`. The [CLI](../../src/kvcue/cli.py) chooses a new or saved workload.
2. The [workload generator](../../src/kvcue/experiments/workload.py) fixes the
   arrival times, shared prefix groups and token counts up front. A slow
   response cannot delay the next arrival.
3. The [BLIS adapter](../../src/kvcue/adapters/blis.py) checks the executable,
   copies the [scenario](../../configs/blis/scenario.yaml) and
   [routing policy](../../configs/blis/load-only.yaml), translates requests
   into a CSV trace, then calls `blis replay`.
4. BLIS advances a simulated clock. Its embedded llm-d router scores workers
   by active requests. Each worker can reuse its own cached prefixes, even
   though the router has no information about prefix matches.
5. The [runner](../../src/kvcue/experiments/runner.py) checks request IDs,
   arrival times, token counts and timings. The
   [metrics code](../../src/kvcue/experiments/metrics.py) counts outcomes
   and calculates latency percentiles over completed requests.
6. The [report](../../src/kvcue/experiments/reporting.py) joins the request
   rows with their prefix groups and displays the timings in milliseconds.

## 3. Save a baseline and inspect a cache hit

Create a fresh workspace for each walkthrough. Keep the printed path so
you can set `lab` again if you open another terminal.

```sh
mkdir -p runs
lab=$(mktemp -d runs/walkthrough.XXXXXX)
echo "$lab"
make baseline ARGS="--seed 42 --requests 1000 --out $lab/base"
make report RUN="$lab/base"
head -n 26 "$lab/base/trace.json"
head -n 3 "$lab/base/results.jsonl"
```

The request ID is its zero-based position in `trace.json`. With seed 42,
compare the first and third requests in this run.

| Request | Prefix group | Worker | Prompt tokens | Local tokens reused |
| ---: | ---: | --- | ---: | ---: |
| 0 | 3 | instance_0 | 273 | 0 |
| 2 | 3 | instance_0 | 315 | 256 |

Request 0 starts with a cold cache. Request 2 reaches the same worker with
the same 256-token prefix and a new 59-token suffix. The worker reuses the
prefix, leaving 59 uncached prompt tokens. This is ordinary local reuse.
No client has sent a prefetch hint.

| File inside `$lab/base/` | What to look for |
| --- | --- |
| `report.md` | Readable summary with charts. Open in a Markdown preview or read in a terminal |
| `trace.json` | Portable input for replay, including the seed and arrival times |
| `results.jsonl` | One JSON record per request with worker, status, cache hits and timing |
| `summary.json` | Simulator version, resources, outcome counts and latency percentiles |
| `raw/scenario.yaml`, `raw/load-only.yaml` | Exact configuration used for this run |
| `raw/trace.yaml`, `raw/trace.csv` | BLIS inputs. Its CSV stores suffix length in `input_tokens` and prefix length separately |
| `raw/version.json`, `raw/blis.log`, `raw/result.json` | Engine versions, modeling warnings and original simulator output |

## 4. Check reproducibility

Replay the saved requests with their original configuration and two workers.
Each run starts with empty caches. A trace preserves the workload only.

```sh
make baseline ARGS="--trace $lab/base/trace.json --config $lab/base/raw --workers 2 --out $lab/replay"
cmp "$lab/base/results.jsonl" "$lab/replay/results.jsonl" &&
  cmp "$lab/base/summary.json" "$lab/replay/summary.json" &&
  echo "Request rows and summaries match"
```

The confirmation means both files matched byte for byte. The first comparison
checks individual worker assignments, cache counts and latencies. The second
checks the aggregates and backend metadata. Logs can have different timestamps.

## 5. Halve the cache budget

Change one setting in a copy of the saved configuration. This reduces the
per-device KV budget from 128 MiB to 64 MiB while keeping arrivals, workers
and routing fixed. The original files stay intact.

```sh
mkdir "$lab/small-config"
cp "$lab/base/raw/load-only.yaml" "$lab/small-config/"
sed 's/kv_cache_memory_bytes: 134217728/kv_cache_memory_bytes: 67108864/' \
  "$lab/base/raw/scenario.yaml" > "$lab/small-config/scenario.yaml"
grep kv_cache_memory_bytes "$lab/small-config/scenario.yaml"
make baseline ARGS="--trace $lab/base/trace.json --config $lab/small-config --out $lab/small"
```

Compare the two saved runs and optionally save the comparison as Markdown.

```sh
make report RUN="$lab/base" COMPARE="$lab/small" | tee "$lab/comparison.md"
```

Each change is the comparison value minus the reference value. The latency
bars share one scale. A positive change means a longer wait. KVCue verifies
that both input traces match, including the seed. Check the saved YAML files
to confirm which settings changed.

Check **outcomes first**. Both reference runs completed all 1,000 requests.
With the smaller cache, usable blocks per worker fell from 203 to 101,
local reuse fell from 165,280 to 92,512 tokens, and p95 time to first
token (TTFT) rose from 79.989 to 100.962 ms. This single simulated workload
shows sensitivity to capacity. It cannot establish a prefetch benefit.

Fields ending in `_us` are microseconds. Divide by 1,000 for milliseconds.
The p95 value is the time by which 95% of completed requests received
their first token. Uncached tokens include new text, so that count alone
cannot measure redundant work. See the [baseline protocol](baseline.md)
for the workload, percentile definitions and limits.

Keep the whole walkthrough directory with your notes, including the Git
revision (`git rev-parse HEAD`) and any local changes (`git status --short`).
Git ignores `runs/` and `.tools/`.

## Worker-local experiments

Run `make setup-blis` once as described above. The simulation requires
only the local BLIS executable. The serving plan requires only Python.

```sh
make local-hints
cat runs/local-hints/report.md
make local-serving-plan
cat runs/local-serving-plan/study.json
```

`local-hints` compares identical workloads with hint warming off and on
under the same cache-aware BLIS router. `local-serving-plan` saves the
[nine configurations](../serving/worker-local.md#planned-serving-comparisons)
for a future hardware study. Neither command starts GPU services.
Use `ARGS="--out runs/new-directory"` for another run. The older
`make prefetch` and `make serving-study` commands use shared storage.

### Local load sensitivity

The [load study](local-load.md) pairs hints off and on for the same
foreground requests and background traffic. It uses BLIS on CPU with
local KV only. You can run it without Dynamo, LMCache or a GPU.

Run these commands once in fresh output directories after `make setup-blis`.
They run up to three pairs in parallel. Use `--jobs 1` to reduce CPU use.

```sh
make local-load
make local-load ARGS="--replicate"
```

The first command runs 360 replays across two routing policies, balanced
and uneven traffic, eight steady arrival rates and a burst case. The
second repeats three rates with cache-aware routing on ten new seeds
for 120 more replays. For a quick check with only 12 replays, run
`make local-load ARGS="--out runs/load-smoke --replicate --requests 100 --seeds 80"`.
Choose a new `--out` path each time you collect data.

**If the runs already exist**, open either `report.html` in a browser.
On macOS you can use the following commands.

```sh
open runs/local-load/report.html
open runs/local-load-repeat/report.html
```

Expand a row to compare each seed. Negative p95 changes mean faster
first tokens with hints. Check p99, unhinted p95 and total prefill as well.
The links for each seed lead to individual reports covering all demand,
including background work and primers. The comparison measures foreground
requests separately. For example, inspect the first uneven pair at 280 ms.

```sh
cat runs/local-load/cache-aware/uneven/280/42/off/report.md
cat runs/local-load/cache-aware/uneven/280/42/on/report.md
```

Each study directory also contains `report.md`, the per-seed data in
`summary.json` and the study settings in `study.json`. To validate saved
runs and rebuild the reports offline without replaying the simulation, run

```sh
make local-load ARGS="--summarize runs/local-load"
make local-load ARGS="--summarize runs/local-load-repeat"
```

## Command reference

Run `make baseline ARGS="--help"` to see all flags. You can also invoke
Python directly with `PYTHONPATH=src python3 -m kvcue.cli --requests 10 --format text`.
The Python CLI defaults to JSON for existing scripts. Make defaults to text.

Use `make report RUN=path/to/run` to read a saved run without BLIS, including
older runs with no `report.md`. This validates `trace.json`, `results.jsonl`
and `summary.json` in memory and leaves the directory unchanged. Add
`COMPARE=path/to/other` to compare two runs on the same workload.

| Option | Use |
| --- | --- |
| `--seed`, `--requests` | Generate a workload. Defaults are 42 and 1,000 |
| `--clients`, `--lead-ms` | Generate multiple clients and potential hints. Lead defaults to 100 ms |
| `--trace` | Load an existing KVCue trace. Omit generation flags |
| `--prefetch` | Execute hints with the configured storage. `make prefetch` enables shared storage and defaults to the two-client fixture |
| `--preparation` | Choose `warmup` (default), `transfer` or `adaptive`. The two direct modes require shared storage and hints |
| `--expected-lead-ms` | Adaptive estimate of time from hint to demand. Defaults to 100. Does not change the trace |
| `--routing` | Choose `load-only` (default), `load-queue`, `cache-aware` or the `locality-first` diagnostic with any storage or hint setting |
| `--kv-event-delay-us` | Delay KV index updates in microseconds for `cache-aware` or `locality-first`. Default is 0 |
| `--explain-routing` | Save a verbose native log and `raw/routing.jsonl`. Requires `--out` |
| `--workers` | Set the simulated replica count. Default is 2 |
| `--config` | Directory with `scenario.yaml` and `load-only.yaml`. Other policies also need `prefix-routing.yaml.in`. Default is `configs/blis/` |
| `--blis` | Override `KVCUE_BLIS` and the default `.tools/blis` path |
| `--out` | Write to a new directory. Its parent may already exist |
| `--format` | Choose `text` or `json` for terminal output |
| `--shared` | Run B. `make shared` supplies this flag |
| `--shared-mib` | Shared capacity in MiB across workers, default 512 |
| `--host-mib` | CPU staging and cache budget per worker in MiB, default 128 |
| `--device` | Shared storage timing class, one of `nvme_gen4` (default), `nvme_gen3`, `sata_ssd` |
| `--fault` | Shared store behavior, one of `none`, `offline`, `corrupt` |

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| `BLIS missing` or wrong revision | Check `echo "$KVCUE_BLIS"`. Use `unset KVCUE_BLIS` to return to the local build. Setup verifies an existing binary, so move an outdated copy aside before rebuilding |
| `Shared BLIS missing` or `lacks bounded storage support` | Check `KVCUE_BLIS_SHARED` and run `make setup-shared`. An unmodified BLIS binary cannot enforce the requested shared budget |
| `Transfer BLIS missing` or `lacks direct KV transfers` | Check `KVCUE_BLIS_TRANSFER` and run `make setup-transfer` |
| `Policy BLIS missing` or `lacks policy callbacks` | Check `KVCUE_BLIS_POLICY` and run `make setup-policy` |
| `File exists` | Pick a fresh `--out` path, including after a failed run. KVCue protects previous files |
| `expected KVCue trace version 1` | Pass the top-level `trace.json` to `--trace`. The files under `raw/` use BLIS formats |
| BLIS replay failed | Run with `--out`, read `raw/blis.log` and check both YAML files. A partial directory can help explain the failure |
| Replay differs | Compare `trace.json`, both saved YAML files, `backend.workers` and `raw/version.json` before comparing timings |
| `different traces` | Rerun the comparison scenario with `--trace` pointing to the reference run’s `trace.json` |
| `summary does not match` | Check that the summary, trace and request rows came from the same complete run |
| `No module named kvcue` | Run Make from the repository root or include `PYTHONPATH=src` when calling Python directly |
