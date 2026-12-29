# KVCue runbook

Use this guide to run **variant A** on a laptop. You’ll follow a request
through two simulated vLLM workers, check whether a replay is identical,
then halve the KV cache budget and measure the effect.

Run the shell commands from the KVCue repository root in the **same terminal**
(zsh or Bash). If you already have `.tools/blis`, start with the
[smoke test](#2-run-a-smoke-test).

## 1. Set up once

The runner uses Python 3.11+ and Make. BLIS runs on the CPU. You can leave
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
[`scripts/build_blis.py`](../scripts/build_blis.py). The script fetches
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

1. [Make](../Makefile) runs `python3 -m kvcue.cli` with the arguments in
   `ARGS`. The [CLI](../src/kvcue/cli.py) chooses a new or saved workload.
2. The [workload generator](../src/kvcue/experiments/workload.py) fixes the
   arrival times, shared prefix groups and token counts up front. A slow
   response cannot delay the next arrival.
3. The [BLIS adapter](../src/kvcue/adapters/blis.py) checks the executable,
   copies the [scenario](../configs/blis/scenario.yaml) and
   [routing policy](../configs/blis/load-only.yaml), translates requests
   into a CSV trace, then calls `blis replay`.
4. BLIS advances a simulated clock. Its embedded llm-d router scores workers
   by active requests. Each worker can reuse its own cached prefixes, even
   though the router has no information about prefix matches.
5. The [runner](../src/kvcue/experiments/runner.py) checks request IDs,
   arrival times, token counts and timings. The
   [metrics code](../src/kvcue/experiments/metrics.py) counts outcomes
   and calculates latency percentiles over completed requests.
6. The [report](../src/kvcue/experiments/reporting.py) joins the request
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
| `--trace` | Load a KVCue `trace.json`. Omit both generation flags |
| `--workers` | Set the simulated replica count. Default is 2 |
| `--config` | Directory with both YAML files. Default is `configs/blis/` |
| `--blis` | Override `KVCUE_BLIS` and the default `.tools/blis` path |
| `--out` | Write to a new directory. Its parent may already exist |
| `--format` | Choose `text` or `json` for terminal output |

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
| `make test` | Unit tests plus real BLIS replay, capacity and missing-binary cases |
| `make check` | Ruff formatting and lint checks, then the full test suite |

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| `BLIS missing` or wrong revision | Check `echo "$KVCUE_BLIS"`. Use `unset KVCUE_BLIS` to return to the local build. Setup verifies an existing binary, so move an outdated copy aside before rebuilding |
| `File exists` | Pick a fresh `--out` path, including after a failed run. KVCue protects previous files |
| `expected KVCue trace version 1` | Pass the top-level `trace.json` to `--trace`. The files under `raw/` use BLIS formats |
| BLIS replay failed | Run with `--out`, read `raw/blis.log` and check both YAML files. A partial directory can help explain the failure |
| Replay differs | Compare `trace.json`, both saved YAML files, `backend.workers` and `raw/version.json` before comparing timings |
| `different traces` | Rerun the comparison scenario with `--trace` pointing to the reference run’s `trace.json` |
| `summary does not match` | Check that the summary, trace and request rows came from the same complete run |
| `No module named kvcue` | Run Make from the repository root or include `PYTHONPATH=src` when calling Python directly |
