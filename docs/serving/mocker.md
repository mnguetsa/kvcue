# Milestone 7.1 · Live Dynamo routing on CPU

This experiment runs the NVIDIA Dynamo frontend, two
[Mocker workers](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/docs/fern/pages/cli/operations/simulation-with-dynosim/mocker-live-simulation.mdx)
and a timed HTTP client. The router and streaming requests are real.
Mocker simulates generation, scheduling, and block reuse. The workers
have separate local caches. There is no shared KV store, client prefetch,
model execution, or GPU. Keep these observations separate from the
[GPU comparison](shared-hardware.md) and [real CPU tensor check](cpu-transport.md).

## Local results

The paired run used Linux ARM64 in Docker Desktop, three virtual CPUs,
a 3 GiB memory limit, Python 3.12.16, Dynamo and runtime 1.8.0,
Pydantic 2.13.5 and Transformers 4.57.3. All 1,920 foreground and
792 background requests completed across seeds 67, 68 and 69.
The [GPU plan](shared-hardware.md) and both [offline replays](dynosim.md)
used the same six schedules. For each row, rates and counts cover all
three seeds. Latencies and peak waiting are medians of the three
per-seed values. TTFT is measured from actual submission.

| Workload | Router | Owner routes | Full local hits | Owner peak waiting | p50 ms | p95 ms | p99 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross-client | Round-robin | 240/480 | 456/480 | 1 | 23.78 | 30.38 | 35.49 |
| Cross-client | KV-aware | 242/480 | 456/480 | 1 | 23.11 | 30.57 | 34.48 |
| Busy owner | Round-robin | 240/480 | 432/480 | 41 | 34.41 | 2,231.38 | 2,340.97 |
| Busy owner | KV-aware | 4/480 | 432/480 | 16 | 24.71 | 61.25 | 74.16 |

With pressure, the KV router sent 476 of 480 foreground requests
away from the owner. It reduced p95 in every seed while full-prefix
hits stayed equal. That points to queue avoidance. Without pressure,
the small p95 difference changed sign across seeds. Host dispatch lag
alone reached about 12 ms at p95 in that scenario. These measurements
cannot establish a benefit from hints or predict GPU latency.

## Run in an isolated Linux environment

Use a dedicated Linux environment with a compatible
[Dynamo 1.8.0 runtime wheel](https://pypi.org/project/ai-dynamo-runtime/1.8.0/#files),
Python 3.11 or newer, and no externally published ports. The frontend
binds to loopback port 8100. Worker metrics use ports 8190 and 8191.
Dynamo uses a fresh directory for file discovery on each start.

Install the frontend, worker and optional offline replay adapter in a
separate environment. The [requirements](../../requirements/dynamo.txt)
also pin the Pydantic version supported by this runtime.

```sh
python3.12 -m venv .tools/dynamo-env
. .tools/dynamo-env/bin/activate
python -m pip install -r requirements/dynamo.txt
python -m pip check
```

Use the same pinned tokenizer as the [GPU launcher](deployment.md).
If the CPU validation snapshot is already available in `.tools/hf`,
omit the tokenizer download and leave `KVCUE_MOCKER_MODEL` unset.
Otherwise, fetch these public files once during setup.

```sh
export KVCUE_MOCKER_MODEL="$PWD/.tools/mocker-model"
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
    local_dir=os.environ["KVCUE_MOCKER_MODEL"],
    allow_patterns=["config.json", "generation_config.json", "tokenizer*.json"],
)
PY
```

Run from the repository root with the prepared environment active.
The CLI checks package versions and the hashes of the tokenizer,
tokenizer settings and model configuration before launching workers.
No weights or GPU drivers are required. The workers use local files and
offline mode.

```sh
python3 -m dynamo.frontend --help >/dev/null
python3 -m dynamo.mocker --help >/dev/null
PYTHONPATH=src python3 scripts/serving/mocker.py --out runs/mocker-smoke --requests 8 --seeds 67
cat runs/mocker-smoke/report.md
PYTHONPATH=src python3 scripts/serving/mocker.py --out runs/mocker-study --requests 160 --seeds 67 68 69
```

Each output path must be new. A smoke run starts four fresh stacks per
seed. A three-seed run starts twelve. The script stops only processes
it created, including after a failure or interruption.

## What changes between runs

The [Dynamo router configuration](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/docs/fern/pages/reference/components/frontend-configuration.mdx)
changes from `round-robin` to `kv`. Each scenario and seed uses both
modes in a seeded order. Workers use the same
[Mocker settings](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/docs/fern/pages/reference/components/mocker-cli-reference.mdx)
for both modes. Each worker models 4,096 local blocks of 16 tokens, with
eight concurrent sequences, an 8,192-token maximum context, and Mocker's
default timing model. The `vllm` engine type selects a simulated scheduler.
No measurements from a target GPU calibrate these times.

1. Read two distinct worker IDs from the Mocker metrics endpoints.
   Each ID is hexadecimal in Prometheus and decimal on the HTTP route.
2. Probe a new 256-token prefix on the owner twice and on the alternate
   worker once, changing the suffix each time. Check the actual route of
   every pinned probe. A reported remote hit or missing local reuse
   fails the run. Absent cache telemetry remains unknown.
3. Prime every public fixture prefix on the owner. Replay the same
   [seeded serving schedule](../../src/kvcue/serving/plan.py) in each
   arm, with no signals sent even though the saved fixture includes
   their schedules. Foreground demand is never pinned.
4. In `cross-client`, eight clients access public prefixes published
   by a different client. In `busy-owner`, each client returns to its
   own public fixtures while twelve pinned background requests arrive
   at the owner every 800 ms. Each asks for 96 output tokens. Inspect
   pressure failures and actual waiting counters before reasoning about
   queue relief. A burst alone cannot prove that the owner queued.

## Read the evidence

- `manifest.json` records packages, model identity, worker options,
  seeds, settings and environment. `status.json` distinguishes a
  completed experiment from a partial run.
- Each scenario and seed has one `schedule.json`. Within each router
  directory, `probe.json` and `priming.json` record placement before
  replay, and `observations.json` records foreground requests, owner
  pressure, and simulated worker gauges sampled about every 200 ms.
  A short queue can fall between samples.
- `results.json` records per-arm observations and `report.md` summarizes
  TTFT, dispatch lag, routing, errors and full-prefix hits. TTFT starts
  at HTTP submission and ends on the first token ID or nonempty text.
  The timer includes host scheduling and transport overhead. Successful
  foreground responses supply the percentiles. Failures are shown
  separately and make the run incomplete. Missing cache counts are
  excluded from the observed denominator.
- A route to the alternate worker does not prove a cache transfer. That
  worker may compute a prefix on its first encounter and reuse its own
  copy later. Compare the two routing modes within the same seed. Avoid
  hardware or client-hint performance claims from these timings.
