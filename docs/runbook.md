# KVCue runbook

Use this guide to run **A–D and the controls** on a laptop. Follow a
request through two simulated vLLM workers, check replay, halve the local KV
budget, [test shared storage](#6-test-shared-storage),
[send hints from multiple clients](#8-replay-client-hints) and
[compare routing policies](#9-compare-routing-policies). See
[section 10](#10-test-direct-kv-transfers) for dedicated transfers and
adaptive admission. [Section 11](#11-sweep-shared-cache-capacity) runs
the milestone 5 capacity study. [Section 12](#12-test-prefix-length-and-client-signals)
tests prefix length, traffic, reuse, signal quality and admission.
[Section 13](#13-test-shared-io-policies) covers duplicate writes, equal
bandwidth budgets and demand-time retrieval. For real model weights,
go directly to [section 14](#14-validate-kv-on-cpu). The Dynamo,
LMCache and vLLM experiment is in
[section 15](#15-run-the-two-worker-serving-experiment).

Run the shell commands from the KVCue repository root in the **same terminal**
(zsh or Bash). If you already have `.tools/blis`, start with the
[smoke test](#2-run-a-smoke-test).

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

## 6. Test shared storage

Use macOS or Linux. Run `make setup-shared` once with Git and Go 1.27.4,
or set `KVCUE_BLIS_SHARED` to the matching storage-enabled executable. This
build lives at `.tools/blis-shared` alongside the original `.tools/blis`.
The version string includes `dirty` because the build script applies the
repository’s storage patch to a temporary checkout. It checks the upstream
commit and the storage interface version before installing.

```sh
make setup-shared
mkdir -p runs
study=$(mktemp -d runs/shared.XXXXXX)
echo "$study"
make baseline ARGS="--trace configs/traces/cross-worker.json --out $study/local"
make shared ARGS="--trace $study/local/trace.json --out $study/shared"
cat "$study/shared/raw/storage.jsonl"
```

Read the last two request rows in each report. In A, worker 1 processes all
288 prompt tokens. In B, it retrieves 256 and computes the remaining 32.
Find the `read` event for `request_1`. Its `worker` is `instance_1` and
`source_blocks` attributes 16 blocks to `instance_0`. That is direct evidence
of a simulated cross-worker read. The `External` column alone also includes
worker-local CPU cache hits.

Try a device with lower bandwidth and three ways a transfer can fail.

```sh
make shared ARGS="--trace $study/local/trace.json --device sata_ssd"
make shared ARGS="--trace $study/local/trace.json --shared-mib 1"
make shared ARGS="--trace $study/local/trace.json --fault offline"
make shared ARGS="--trace $study/local/trace.json --fault corrupt"
```

The slower device should still return the prefix. In the other three runs,
both requests should complete with all 576 input tokens uncached. A corrupt
read consumes transfer time before the worker recomputes.

### Compare the 1,000-request workload

```sh
make baseline ARGS="--seed 42 --requests 1000 --out $study/a"
make shared ARGS="--trace $study/a/trace.json --out $study/b"
make report RUN="$study/a" COMPARE="$study/b" | tee "$study/comparison.md"
make shared ARGS="--trace $study/a/trace.json --shared-mib 64 --out $study/small"
make report RUN="$study/b" COMPARE="$study/small"
```

Compare completion counts before latency. Read the host and shared token
counts separately, then check peak occupancy, evictions and transfer jobs.
To repeat a custom B run, reuse its trace, worker count and `--config`
directory and pass the same storage options recorded in `raw/shared.json`.
The [shared-cache protocol](shared-cache.md) explains the results and limits.

## 7. Diagnose TTFT

With both BLIS executables installed, choose a new output directory. The
default runs 12 simulations of 1,000 requests each for seed 42. The second
command repeats the full [TTFT study](ttft-analysis.md) across five seeds.

```sh
make diagnose-ttft
cat runs/ttft-study/report.md
head -n 6 runs/ttft-study/42/requests.csv
make diagnose-ttft ARGS="--out runs/ttft-repeat --seeds 42 43 44 45 46"
```

In the report, compare local and shared rows with the same spacing or output
length. The timing columns use milliseconds. The offline and fast-read rows
use the original arrivals. The fast-read run archives the 10× read rate
override under `raw/overlay/`. Use this target to reproduce that override.

Each seed's `requests.csv` pairs the original A and B runs by request ID,
slowest B first. All times are **microseconds since arrival**. For a request
with reads, subtract `first_submit_us` from `last_finish_us` for the span
across all reads, including any gaps. Subtract `last_finish_us` from
`b_schedule_us` to see how long it waited after the last read. A negative
value means a job finished after scheduling. Check the job's status in
`shared/raw/storage.jsonl` before attributing any wait to it. Empty read
times indicate that no shared read job was recorded.

## 8. Replay client hints

Build both executables once with `make setup-blis` and `make setup-shared`.
All commands below use the Python gateway in simulated time. Run from the
repository root. Choose a new output directory for each study.

### Watch two clients exchange public prefixes

```sh
study=runs/client-demo
trace=configs/traces/multi-client.json
make shared ARGS="--trace $trace --out $study/demand"
make prefetch TRACE="$trace" ARGS="--out $study/early"
make report RUN="$study/demand" COMPARE="$study/early"
cat "$study/early/raw/hints.jsonl"
grep '"op": "read"' "$study/early/raw/storage.jsonl"
```

In the per-request rows, compare IDs 2 and 3. Each changes from 256 external
tokens to 256 local tokens. Look for `source_clients` in the read log.
Alpha's warm-up should load 16 blocks from beta and vice versa. Both
clients use the event ID `turn-2` independently. Only the two groups in
`public_prefixes` are shared. To isolate speculative computation without
shared retrieval, run `make baseline ARGS="--trace $trace --prefetch"`.

### Move a private prefix away from a busy worker

```sh
make prefetch TRACE=configs/traces/busy-worker.json ARGS="--out $study/busy"
cat "$study/busy/raw/hints.jsonl"
make hint-study ARGS="--out $study/controls"
cat "$study/controls/report.md"
```

Inspect `source_outstanding`, `source_awaiting_schedule` and
`target_outstanding` at dispatch. The first worker has 12 outstanding,
including four waiting for their first scheduled batch. The second worker
has none. Compare the source and demand workers and check that cross-client
bytes stay at zero. The study also tests 50, 20 and 0 ms lead times and
cancellation before dispatch. Look at follow-up latency and all-demand
p95 separately.

### Generate a sustained workload

```sh
make shared ARGS="--seed 42 --requests 1000 --clients 8 --lead-ms 100 --out $study/load"
make prefetch TRACE="$study/load/trace.json" ARGS="--out $study/load-hints"
make report RUN="$study/load" COMPARE="$study/load-hints"
make hint-study ARGS="--out $study/five-seeds --seeds 42 43 44 45 46"
```

The first run generates the hints and ignores them. The second enables
them on the same input. For a single generated run you can also use
`make prefetch ARGS="--clients 8 --requests 1000 --lead-ms 100"`.
The final command runs both controlled fixtures
and 20 sustained simulations with 100 and 200 ms of notice. Read
`$study/five-seeds/report.md` alongside the [results and measurement
limits](client-hints.md). Each linked run includes its native trace,
timing, workload and output files.

## 9. Compare routing policies

Use the [storage-enabled executable](#6-test-shared-storage). Start with
one private prefix on a busy worker. The first run uses cache-aware
routing alone. The second runs variant D with the same trace and policy.

```sh
mkdir -p runs
routes=$(mktemp -d runs/routing.XXXXXX)
trace=configs/traces/busy-worker.json
make shared ARGS="--trace $trace --routing cache-aware --explain-routing --out $routes/route"
make prefetch TRACE="$trace" ARGS="--routing cache-aware --explain-routing --out $routes/both"
make report RUN="$routes/route" COMPARE="$routes/both"
tail -n 1 "$routes/route/raw/routing.jsonl"
tail -n 2 "$routes/both/raw/routing.jsonl"
```

Find demand ID 25. Without hints, worker 0 has 12 requests in flight and
holds 16 of 18 prompt blocks. Worker 1 is idle and wins 4.000 to 1.778.
It retrieves 256 tokens from shared storage. With hints, warm-up ID 26
arrives before demand and retrieves those tokens. ID 25 then sees a local
hit. Its TTFT drops from 44.444 to 37.064 ms. The burst's overall p95 stays
the same. Look at individual requests in small traces.

Each line lists the eligible workers, their normalized scores and the chosen
worker. The queue value is a score, with 1 for the shortest sampled queue.
An absent value means no sample. The token counts are the actual outcome.
Use `--explain-routing` on short runs since the native `raw/blis.log` can
grow to tens of megabytes for 1,000 requests.

### Change one input at a time

```sh
trace=configs/traces/multi-client.json
make shared ARGS="--trace $trace --routing load-queue"
make shared ARGS="--trace $trace --routing cache-aware"
make shared ARGS="--trace $trace --routing cache-aware --kv-event-delay-us 700000"
make prefetch TRACE=configs/traces/hot-prefix.json ARGS="--routing cache-aware"
```

The first two runs isolate the prefix score. Check that shared reads drop
from 80 MiB to zero as each client finds the other client's public blocks
locally. The third delays KV notifications by 700 ms. The blocks still
exist, but the router cannot see them in time. The fourth tests three clients
competing for one prefix. See [policy weights and results](routing.md).

### Reproduce the study

```sh
make routing-study ARGS="--out $routes/quick"
make routing-study ARGS="--out $routes/five --seeds 42 43 44 45 46 --lead-ms 100 200"
cat "$routes/five/report.md"
pair="$routes/five/seed-42-100ms"
make report RUN="$pair/cache-aware" COMPARE="$pair/cache-aware-hints"
```

The quick study runs 24 controlled replays with worker scores and six
sustained runs at seed 42 with 100 ms notice. The full command runs 84
replays. In each sustained table the change column compares policies at
the same hint setting. The paired summary below it shows what happens
when you add hints to cache-aware routing. A negative change means faster
first tokens. The final command inspects that comparison for one seed.

For a non-default policy, `raw/routed.yaml` and `raw/picker.yaml` are the
active inputs. The original scenario, picker and template remain alongside
them. To replay, pass `--config` the saved `raw/` directory, repeat the
original flags and use a fresh output directory.

```sh
make prefetch TRACE="$routes/both/trace.json" ARGS="--config $routes/both/raw --routing cache-aware --explain-routing --out $routes/replay"
cmp "$routes/both/raw/routing.jsonl" "$routes/replay/raw/routing.jsonl"
cmp "$routes/both/results.jsonl" "$routes/replay/results.jsonl"
```

## 10. Test direct KV transfers

Build the third executable once with Git and Go 1.27.4 on macOS or Linux.
If you already have the matching binary, set `KVCUE_BLIS_TRANSFER` to
its path and skip the build. The new build applies both simulator patches.
The two earlier binaries stay in place.

```sh
make setup-transfer
mkdir -p runs
copies=$(mktemp -d runs/copies.XXXXXX)
echo "$copies"
trace=configs/traces/busy-worker.json
make prefetch TRACE="$trace" ARGS="--routing cache-aware --preparation transfer --explain-routing --out $copies/direct"
cat "$copies/direct/raw/hints.jsonl"
tail -n 1 "$copies/direct/raw/routing.jsonl"
tail -n 1 "$copies/direct/results.jsonl"
```

In `hints.jsonl`, the target is worker 1. At `dispatch_us` 401000, worker 0
has eight running and four waiting requests. Worker 1 needs 16 blocks.
At `ready_us` 406992 it has installed 256 tokens. Demand ID 25 arrives
at 601000, reuses all 256 locally and produces its first token 37.064 ms
later. The native `trace.csv` contains demand only. `transfers.json` holds
the schedule, `storage.jsonl` records reads and their publishers, and
`routing.jsonl` shows how llm-d routed demand.

### Try adaptive admission

```sh
trace=configs/traces/competing-reads.json
make prefetch TRACE="$trace" ARGS="--routing cache-aware --preparation transfer --out $copies/both"
make prefetch TRACE="$trace" ARGS="--routing cache-aware --preparation adaptive --out $copies/adaptive"
make report RUN="$copies/both" COMPARE="$copies/adaptive"
cat "$copies/adaptive/raw/hints.jsonl"
```

Two clients request different public prefixes from another client. With
adaptive admission, look for `link_busy` on the second hint. Its final
request still runs. Compare the speculative bytes and per-request TTFT.
To test a pessimistic estimate on this same trace, add
`--expected-lead-ms 5` to adaptive mode and choose a new output directory.
The decision becomes `short_lead` when the expected time remaining after
dispatch cannot cover the copy.

### Run the matched study

```sh
make transfer-study ARGS="--out $copies/quick"
make transfer-study ARGS="--out $copies/five --seeds 42 43 44 45 46 --lead-ms 100 200"
cat "$copies/five/paired.json"
pair="$copies/five/seed-42-100ms"
make report RUN="$pair/off" COMPARE="$pair/adaptive"
```

The quick study runs 20 simulations. The full command runs 56. Both
produce a linked `report.md` and per-seed p95 changes in microseconds in
`paired.json`. All four modes run on the transfer binary. For generated
workloads the study sets the expected notice to the configured lead for
each scenario. Single CLI runs use a separate 100 ms estimate by default.
See the [results and modeling limits](transfers.md).

## 11. Sweep shared cache capacity

Use the [transfer build](#10-test-direct-kv-transfers) for every policy.
The [study command](../scripts/study_capacity.py) checks for that binary
at `.tools/blis-transfer` or `KVCUE_BLIS_TRANSFER`. All processes run locally.

```sh
mkdir -p runs
study=$(mktemp -d runs/capacity.XXXXXX)
echo "$study"
make capacity-study ARGS="--out $study/small --requests 50 --capacities-mib 512 1024"
make capacity-study ARGS="--out $study/full --seeds 42 43 44 45 46 --jobs 2"
```

The small run checks the pipeline in 15 replays. Use the full command
to reproduce the [five-seed results](capacity.md). It generated about
354 MiB of files here. Each `--out` directory must be new. With no flags,
`make capacity-study` runs seed 42 for all five sizes and writes 33
replays under `runs/capacity-study/`.

The full study generates one trace of 1,000 requests per seed. Eight
clients send eligible hints 100 ms before demand to a two-worker system.
Each seed runs A, A + routing and C once. It then runs B, B + hints,
B + routing, D1, D2 and D3 at each shared budget of 512, 1024, 2048,
4096 and 8192 MiB. This makes 165 cold replays. `--jobs 2` runs two
independent simulators concurrently. It leaves the worker count and
traffic in each simulation unchanged. The default is one process.

### Read and verify the results

```sh
cat "$study/full/report.md"
head -n 2 "$study/full/results.csv"
pair="$study/full/seed-42/1024MiB"
make report RUN="$pair/B+routing" COMPARE="$pair/D2"
head -n 3 "$pair/D2/raw/hints.jsonl"
```

- **`report.md`** links every run. Compare D2 with B + routing in the
  same row of the [results table](capacity.md#what-changes-when-hints-arrive-early)
  to measure the effect of hinting. Compare D2 at two sizes to see the
  effect of capacity. The summary checks the portable trace and the native
  demand rows, excluding extra warm-up jobs, before reporting differences.
- **`paired.svg`** shows p95 TTFT changes for direct and adaptive reads.
  Each dot is one seed. Left of zero means faster than the same shared
  store and router without hints. The diamond is the mean change.
- **`results.csv`** has one row per replay. `shared_mib=0` means local-only.
  Timing fields ending in `_us` use microseconds. `all_available` counts
  targets missing blocks where the store could supply every missing one.
  Divide by `needs_blocks` when positive. A policy can still skip the read.
  `new_local_matches` counts matches where the control lacked a full local
  prefix. `hint_delta_local_tokens` includes gains and losses on all demand.
  The `tail_` fields describe the slowest 5% of each run, rounded up.
- **`plan.json`** records the settings, policy definitions and environment.
  The illustrative on-time rate counts completed requests with TTFT at
  most 150 ms per simulated second from first arrival to last demand
  completion. No deployment SLO or price is assumed.

To recheck saved runs and regenerate just the Markdown, SVG and CSV,
run the following command. It needs the complete directory tree and
works without BLIS.

```sh
make capacity-study ARGS="--summarize $study/full"
```

## 12. Test prefix length and client signals

Run `make setup-transfer` first. The command upgrades a recognized
version 1 transfer extension after the new binary passes verification.
The [version 2 patch](../scripts/blis/transfer.patch) preserves event
order when a direct read lands during a model batch. A custom executable
supplied through `KVCUE_BLIS_TRANSFER` must also support version 2.

```sh
make setup-transfer
mkdir -p runs
prefixes=$(mktemp -d runs/prefixes.XXXXXX)
echo "$prefixes"
make prefix-study ARGS="--out $prefixes/smoke --requests 48 --lengths 256 2048 --spacings 6"
```

The short command checks the pipeline. For the [research results](prefixes.md)
run the two sweeps and the two follow-ups below. Each `--out` directory
must be new. The [profile definitions](prefixes.md#sharing-and-signal-quality)
explain how the study changes reuse, lead time, mistakes and cancellations.

```sh
make prefix-study ARGS="--out $prefixes/length --seeds 42 43 44 45 46 --jobs 2"
make prefix-study ARGS="--out $prefixes/profiles --lengths 2048 --spacings 6 --profiles mixed private public sticky jitter wrong abandon combined --seeds 42 43 44 45 46 --jobs 2"
make prefix-study ARGS="--out $prefixes/repeat-512 --lengths 512 --spacings 1 --seeds 47 48 49 50 51 52 53 54 55 56 --jobs 2"
make prefix-study ARGS="--out $prefixes/repeat-1024 --lengths 1024 --spacings 6 --seeds 47 48 49 50 51 52 53 54 55 56 --jobs 2"
```

With no flags `make prefix-study` uses seed 42, 400 requests, prefix
lengths 256, 512, 1024 and 2048, the mixed profile, arrival multipliers
1 and 6, and an 8192 MiB shared store. It writes 48 replays and four
isolated calibration runs to `runs/prefix-study/`. The script runs all
combinations of the supplied lengths, spacings, profiles and seeds.
Use `--shared-mib` for another shared budget. Prefixes must be multiples
of 16 from 16 through 2048. `--jobs` sets local simulator concurrency.

### Interpret a comparison

```sh
cat "$prefixes/length/report.md"
head -n 2 "$prefixes/length/results.csv"
case_dir="$prefixes/length/seed-42/mixed-1x/512tok"
make report RUN="$case_dir/shared" COMPARE="$case_dir/direct"
head -n 3 "$case_dir/cost/raw/hints.jsonl"
cat "$prefixes/length/calibration/512/report.md"
make prefix-study ARGS="--summarize $prefixes/length"
```

- **Read across one row** in `report.md`. Local versus Shared shows the
  effect of the storage tiers. Shared versus Direct adds client reads.
  Server replaces the client with a predictor. Adaptive and Cost apply
  different checks before starting client reads.
- **Look at `paired.svg`** for individual seed changes relative to Shared.
  Left means faster. A dot near zero can hide large changes in traffic.
  Compare the mean wait, mean TTFT and p99 with read and write volume.
  Check first versus last quarter scheduling delays before interpreting
  latency at high load.
- **Compare Write MiB with Published MiB.** The simulator charges for
  scheduling writes even when blocks are already present at completion.
  In `raw/storage.jsonl`, inspect events with `op` equal to `store`.
  When `accepted` equals `chunks`, the difference between `accepted` and
  `written` counts duplicate blocks. Rejected blocks can also account for
  a gap between scheduled and published bytes.
- **Look at speculative reads and matches** to see how often prepared KV
  served a request from another client or moved work to a shorter queue.
  A local match shows reuse. The paired latency comparison measures
  whether the overall workload benefited.
- **Inspect `results.csv`** for per-run timings, preemptions, matches,
  uncached tokens, forecast accuracy, cancelled reads and skipped work.
  Divide `correct` by `linked` when positive to measure how often a signal
  named the right prefix among signals linked to a request. This count
  includes rejected signals. `vs_shared_us` is the policy's p95 minus
  Shared p95 for the same workload. Negative values favor the policy.
- **Inspect `raw/hints.jsonl`** for target choices. In Cost, `estimated_us`
  is estimated read duration and `recompute_us` is the estimated prefill
  work for missing blocks, based on the separate cold and warm calibration.
- **Rebuild with `--summarize`** to check the study offline and regenerate
  Markdown, CSV and SVG. The study checks the native demand rows separately
  from each signal schedule. The general `make report ... COMPARE=...`
  command requires identical signals too, so use the study report to
  compare Server with Direct.

## 13. Test shared I/O policies

Use `make setup-policy` once to build `.tools/blis-policy` on macOS or
Linux. It includes the earlier storage and direct transfer extensions.
The existing executables stay in place. To use a matching external
binary, set `KVCUE_BLIS_POLICY` to its path. This target verifies the
policy marker and runs native regression tests during a fresh build.

### Start with one seed

```sh
make setup-policy
mkdir -p runs
study=$(mktemp -d runs/policies.XXXXXX)
echo "$study"
make policy-study ARGS="--out $study/smoke --requests 80 --jobs 2"
cat "$study/smoke/report.md"
```

Choose a new `--out` directory for each experiment. With no arguments,
`make policy-study` writes to `runs/policy-study`. It calibrates one
worker, then runs 17 cold replays on the same 400 requests from seed 42.
Defaults are the mixed profile, 1,024 prefix tokens, 6× arrival spacing,
two workers, 8 GiB shared and NVMe Gen4 timing. `--jobs` controls the
number of simulator processes on your machine.

### Read the policy names

| Name | What it tests |
| --- | --- |
| `local` | Cache-aware routing without shared storage |
| `shared` | On-demand shared reads with write filtering and no hints |
| `client` and `server` | Client hints and history-based predictions with equal speculative limits |
| `raw-` prefix | Disable write filtering. Compare `raw-client` with `client` |
| `-open` suffix | Remove the rate cap. Keep gateway limits and the simulated links |
| `-adaptive` suffix | Compare fetching with recomputing at demand. The earlier D3 policy checks speculative reads instead |
| `-projected` suffix | Project the remaining transfer time and credit potential overlap with other prompt work. Opt in with `--projected` |
| `-recompute` suffix | Decline new shared reads at demand. Local KV, host hits and already prepared KV remain usable |

With `--demand-only` the study runs five policies, covering local routing,
both shared write modes and the two demand alternatives. To vary storage,
use `--shared-mib` or `--device`. The rate in `--rate-mib-s` and initial
credit in `--burst-mib` apply only to speculative reads. A burst smaller
than a full read can prevent its dispatch even on an idle link.

### Reproduce the measured results

The following commands reproduce the [I/O study](policies.md) in ten
directories. Run individual commands to inspect a subset. Keep the same
terminal so `$study` points to the directory created above.

```sh
make policy-study ARGS="--out $study/long --seeds 47 48 49 50 51 52 53 54 55 56 --jobs 3"
make policy-study ARGS="--out $study/busy --tokens 512 --spacing 1 --seeds 47 48 49 50 51 52 53 54 55 56 --jobs 3"
make policy-study ARGS="--out $study/tight --rate-mib-s 64 --seeds 47 48 49 50 51 52 53 54 55 56 --jobs 3"

for profile in mixed sticky combined; do
  make policy-study ARGS="--out $study/fresh-$profile --profile $profile --seeds 57 58 59 60 61 --jobs 2"
done

for device in nvme_gen4 nvme_gen3 sata_ssd; do
  make policy-study ARGS="--out $study/slow-$device --spacing 24 --device $device --demand-only --seeds 47 48 49 50 51 --jobs 2"
done
make policy-study ARGS="--out $study/gen3 --device nvme_gen3 --demand-only --seeds 47 48 49 50 51 --jobs 3"
```

### Replay the final decision

Run `make setup-policy` again if you have the first policy executable.
The builder recognizes v1 and upgrades it to `kvcue-policy-v2`.
Saved v1 reports still support offline summaries. The
[final comparison](policies.md#final-demand-decision) adds the projected
policy to each predictor and the no-hint control. This gives 20 arms in
the first command and six per demand-only study.

```sh
make setup-policy
mkdir -p runs
final_dir=$(mktemp -d runs/decision.XXXXXX)
echo "$final_dir"
common="--seeds 62 63 64 65 66 --projected --jobs 3"
make policy-study ARGS="--out $final_dir/busy --tokens 512 --spacing 1 $common"
make policy-study ARGS="--out $final_dir/gen4 --tokens 1024 --spacing 6 --demand-only $common"
make policy-study ARGS="--out $final_dir/gen3 --tokens 1024 --spacing 6 --device nvme_gen3 --demand-only $common"
make policy-study ARGS="--out $final_dir/sata --tokens 1024 --spacing 24 --device sata_ssd --demand-only $common"
grep -m 1 '"op": "demand"' "$final_dir/busy/seed-62/shared-projected/raw/policy.jsonl"
```

In the projected arm, `projected_us` is the transfer estimate before
overlap. `queued_tokens` counts other unfinished prompt tokens.
`overlap_us` is the capped credit and `fetch_us` is the remaining
visible cost. If that cost equals or exceeds `recompute_us` the new
read is declined. The earlier adaptive arm uses flow counts instead.

### Trace one decision

```sh
case_dir="$study/long/seed-47"
make report RUN="$case_dir/raw-client-open" COMPARE="$case_dir/client-open"
head -n 2 "$case_dir/client/raw/hints.jsonl"
grep -m 1 '"op": "write_check"' "$case_dir/client/raw/policy.jsonl"
grep -m 1 '"op": "demand"' "$case_dir/client-adaptive/raw/policy.jsonl"
make policy-study ARGS="--summarize $study/long"
```

- Read `report.md` across each paired comparison. Each time change is the
  first policy minus the second. Parentheses count faster seeds. In
  `paired.svg` each dot represents one seed and diamonds mark the mean.
- Use `results.csv` for actual speculative bytes, demand bytes, uncached
  tokens, latency without a linked client hint and early versus late
  scheduling delays. Compare `client` with `server` in the study report
  because the signal schedules differ.
- In `raw/hints.jsonl`, `bandwidth` means the gateway lacked credit
  for the whole read. In `raw/policy.jsonl`, a write check counts skipped
  blocks. A demand event records the first size estimate and the two
  time estimates. Match its `request` with `raw/storage.jsonl` to see
  actual transfers. A later lookup can change the final block count.
- `--summarize` reads the saved plan and calibration, checks matching
  demand and routing, replays the budget, and reconciles policy events
  with transfer logs before regenerating the report, CSV and SVG. It
  works without a simulator.

## 14. Validate KV on CPU

Use this path independently of BLIS. You need Make, uv, enough memory
for one FP32 model and several GiB of free disk space. The first run
uses the network to install the isolated Python 3.13 environment under
`.tools/validation-env` and download roughly 1.5 GB of public Qwen3
weights and tokenizer data into `.tools/hf`. Setup verifies the pinned
weights checksum. The tests and benchmark then work offline.

```sh
make setup-hardware
make test-hardware
make validate-cpu
cat runs/cpu-validation/report.md
```

- `test-hardware` uses a tiny seeded model. It checks tensor equality,
  private scope isolation, invalid shapes, dtypes and layer names, and
  compares resumed decoding to a full forward pass at each step.
- `validate-cpu` runs the [real-model check](hardware.md). The publisher
  writes public prefix KV and exits. A new process restores that file
  and answers the same question with and without KV. The script refuses
  to overwrite a run and stops on a token or logit mismatch.
- Read `report.md` for medians and ranges. `results.json` contains the
  environment, model revision, individual samples and greedy token IDs.
  Prefix KV lives only in a temporary directory. Model startup and
  tokenization are excluded. `prepared` assumes a correct hint arrived
  early enough for the entire restore. Compare its advance work with
  your expected lead time before interpreting the TTFT difference.

To repeat with a fresh output directory or reduce the working set,
select distinct prefix lengths in the range 1–2,048 tokens. The default
uses 128 and 512 tokens, six trials each and four CPU threads.

```sh
mkdir -p runs
cpu_dir=$(mktemp -d runs/cpu.XXXXXX)
make validate-cpu ARGS="--out $cpu_dir/check --tokens 128 --repeats 3 --threads 2"
cat "$cpu_dir/check/report.md"
```

These commands never provision GPU resources or start an inference
service. See the [serving protocol](serving.md) for experiments
with real client signals, LMCache, vLLM and NVIDIA Dynamo.

## 15. Run the two-worker serving experiment

The [study](serving.md) compares local caching, shared retrieval, server
prediction and client hints. Each arm gets a fresh container. You can
inspect a study without Docker, GPUs or model downloads.

```sh
make test-serving
make serving-plan ARGS="--seeds 67 68 69 --out runs/serving-preview"
cat runs/serving-preview/study.json
head -40 runs/serving-preview/cross-client/67/schedule.json
python3 scripts/serving/stack.py plan
```

The tests use local HTTP fixtures. The plan saves settings, shuffled
execution order and both hint schedules. No latency measurements are
produced. Three seeds × two scenarios × four arms require 24 separate
launches for a real comparison. Setup time is outside TTFT.

### Run on an approved GPU host

Read [deployment and cleanup](serving-deploy.md) first. Use a dedicated
Linux machine with two NVIDIA GPUs, a local Docker daemon and sufficient
budget. The launcher assumes GPUs 0 and 1 are reserved for the study.
It never starts or stops a cloud VM.

```sh
make setup-serving
make serving-check
make serving-study ARGS="--out runs/gpu-smoke --requests 24 --seeds 67"
cat runs/gpu-smoke/report.md
```

Setup fetches the pinned runtime and model. The check verifies the
host, both devices, image and model files. The smoke study exercises
all four arms and both scenarios. Inspect the probes, foreground errors,
pressure errors, queue samples, prefetch outcomes and driver lag before
running a larger campaign. A smoke run is too small to assess tail latency.

```sh
make serving-study ARGS="--out runs/gpu-paired --seeds 67 68 69"
make serving-report RUN=runs/gpu-paired
cat runs/gpu-paired/report.md
```

Use `--scenarios cross-client` or `--scenarios busy-owner` for one
scenario. To change the workload, copy the [paired plan](../configs/serving/paired.json)
and pass `--config path/to/plan.json`. Use a new output directory each
time. The default 150 ms TTFT objective is illustrative. Choose any
different SLO before collecting the runs you intend to compare.

### Inspect the evidence

```sh
arm=runs/gpu-paired/busy-owner/67/client
cat "$arm/probe.json"
head -2 "$arm/hints.jsonl"
head -2 "$arm/demand.jsonl"
cat "$arm/metrics.json"
```

- `study.json` and `host.json` capture the plan, code revision, package
  pins, local image ID and devices. `status.json` distinguishes a finished
  collection from a failed stage. Review the report even after completion.
- Each arm has `trace.json`, `probe.json`, `publication.json` and raw
  streams for demand, pressure, hints and metrics samples. A warm failure
  leaves demand on its normal route. An isolation failure stops the study.
- `serving-report` rechecks stored inputs and regenerates `summary.json`
  and `report.md` without Docker. Review each seed and the paired p95
  differences. A negative client-minus-shared difference favors hints.
  Check client-minus-server to isolate the value of client information.
  Incomplete observations and unavailable counters need separate review.
- For an interrupted run, keep its original artifacts, check for the
  named container using the deployment guide, then rerun into a new
  directory. Stopping a container does not end host billing.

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
