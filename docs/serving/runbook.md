# Serving experiments

Run commands from the project root. The [main runbook](../runbook.md)
explains how to read the published tables without a GPU.

## Worker-local hardware validation

**Review existing results first.** See the [A100 findings](private-hardware.md).
The following commands run offline from the repository root with Python
3.11+. They use the saved files on the machine that collected the study.
The `runs/` directory is excluded from Git.

```sh
make private-report
cat runs/a100-private/measurements/report.md
cat runs/a100-private/private-probe.json
```

Use `make private-report RUN=path/to/measurements` for another copy.
Each trial has `plan.json`, `prime.json`, `requests.json`,
`counters.json` and `run.json`. The report checks cold primes, the planned
schedule, pinning and worker counters. It writes `summary.json` and
`report.md`. Review each seed's change against off. A warm-up counts as
a timely match only if the real request arrived after preparation, ran
on the prepared worker and reused the entire prefix.

**Collect new data only on an approved, dedicated two-GPU host.**
Follow the [host setup](deployment.md#prepare-and-launch) through
`make serving-check`. Skip the older shared-cache study commands.
The following Bash commands keep one deployment running for the whole
comparison. Make sure the output directory is new.

```bash
(
set -euo pipefail
out=runs/a100-private
mkdir -p runs
mkdir "$out"
python3 scripts/serving/stack.py plan > "$out/launch.json"
python3 scripts/serving/stack.py start private
trap 'python3 scripts/serving/stack.py stop' EXIT
blocks=$(curl -fsS http://127.0.0.1:8090/metrics |
  sed -n 's/^vllm:cache_config_info{.*num_gpu_blocks="\([0-9][0-9]*\)".*/\1/p')
PYTHONPATH=src python3 scripts/serving/private_probe.py \
  --blocks "$blocks" --out "$out/private-probe.json"
make private-study ARGS="--out $out/measurements --seeds 67 68 69 --namespace 5000"
python3 scripts/serving/stack.py stop
trap - EXIT
make private-report RUN="$out/measurements"
)
```

The probe uses the measured block count on A. A manual block override
conflicted with the pinned vLLM connector on the A100 host. The probe
checks host restores, misses on B and private-scope isolation before
timing starts. An error exits the subshell and triggers cleanup.

The driver rotates the three hint policies, changes the namespace for
each arm and saves every completed trial immediately. The original
collection ran seed 67 and then seeds 68–69 with starting namespaces
5000 and 5006 in the same deployment. The command above generates that
sequence in one pass. For a shorter test, use just `--seeds 67`.
For a retry on a live deployment, use fresh namespaces and output paths.

Copy the result directory off the host and verify the copy. Stopping
the container releases the GPUs. Terminate any paid VM separately.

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
- `validate-cpu` runs the [real-model check](cpu-transport.md). The publisher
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
service. See the [serving protocol](shared-hardware.md) for experiments
with real client signals, LMCache, vLLM and NVIDIA Dynamo.

## 15. Run the two-worker serving experiment

### Check the components without GPUs

The [validation matrix](shared-hardware.md#evidence-by-experiment) explains which
parts are real in each run. Keep the CPU environments separate. Neither
the Mocker nor the offline scale comparison sends a hint.

| Step | Environment and setup | Run from the repository root | Output |
| --- | --- | --- | --- |
| 7.1 | Linux with [Dynamo and the pinned tokenizer](mocker.md) | `make mocker-study ARGS="--out runs/mocker --requests 160 --seeds 67 68 69"` | `runs/mocker/report.md` |
| 7.2 | Linux with [CPU vLLM and LMCache](cpu-cache.md) | `make cpu-cache RUN=runs/cpu-cache` | `runs/cpu-cache/report.json` |
| 7.3 | [AISim](dynosim.md) on a supported CPU host | `make setup-dynosim` then `make dynosim-study ARGS="--stack engine --seeds 67 68 69"` | `runs/dynosim/report.md` |

Use `ARGS="--model /path/to/checkpoint"` on `make cpu-cache` to use
the [tiny offline checkpoint](cpu-cache.md). The default fetches the
pinned Qwen weights. For the KV-aware version of 7.3, activate the
7.1 environment, fetch the model metadata as in the
[simulation guide](dynosim.md) and run
`make dynosim-study SIM_PYTHON=python3 ARGS="--stack dynamo --seeds 67 68 69 --out runs/dynosim-dynamo"`.
Every experiment requires a fresh output directory.

### Preview 7.4 without starting services

The [study](shared-hardware.md) compares local caching, shared retrieval, server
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

Read [deployment and cleanup](deployment.md) first. Use a dedicated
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
scenario. To change the workload, copy the [paired plan](../../configs/serving/paired.json)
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
  Compare the driver and pressure lag columns with the arrival intervals
  to check whether the client kept up. Inspect `B L2 chunks` for reads
  from shared storage and `B external tokens` for consumption on B.
  A positive warm may have found the prefix in B's host memory already.
  Incomplete observations and unavailable counters need separate review.
- For an interrupted run, keep its original artifacts, check for the
  named container using the deployment guide, then rerun into a new
  directory. Stopping a container does not end host billing.
