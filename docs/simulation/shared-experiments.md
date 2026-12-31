# Shared storage, hints and routing

Start with [BLIS setup](runbook.md#1-set-up-once). Run each section from
the project root in one shell. Use fresh output directories for new runs.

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
