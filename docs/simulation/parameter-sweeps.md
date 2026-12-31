# Capacity, workload and I/O studies

Run commands from the project root. Keep the shell variables for each
experiment in the same terminal.

## 11. Sweep shared cache capacity

Use the [transfer build](shared-experiments.md#10-test-direct-kv-transfers) for every policy.
The [study command](../../scripts/study_capacity.py) checks for that binary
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
The [version 2 patch](../../scripts/blis/transfer.patch) preserves event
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
