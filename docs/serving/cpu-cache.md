# Milestone 7.2 · CPU validation with vLLM and LMCache MP

Can a second vLLM instance consume a prefix produced by the first, both
on demand and after a client hint? This functional check runs two CPU
replicas in sequence to limit memory use. Each replica starts a new
LMCache MP server and a new vLLM engine. Only one temporary filesystem
L2 directory carries KV between them. The original [CPU tensor
test](cpu-transport.md) used Transformers directly. The [GPU study](shared-hardware.md)
adds concurrent workers and Dynamo routing.

## What worked locally

The test ran with vLLM 0.35.0+cpu, LMCache 0.5.8, PyTorch 2.14.0+cpu
and Transformers 5.25.1. The model was the small untrained Qwen3
checkpoint described below. All three final runs started from fresh
storage and passed. Each source published three 128 KiB KV
objects. The target started with a fresh engine and an empty L1.

| Target request | Result with the matching cache key | Control |
| --- | --- | --- |
| Public, no hint | 64 tokens reused on demand | Cold request reused zero |
| Public, hinted | One key warmed before demand, 64 tokens reused | Different model revision loaded zero of one |
| Private | Original tenant reused 64 tokens | Other tenant loaded zero of one and reused zero |

The public prefetch took 7.22, 7.88 and 7.39 ms including HTTP polling.
Those are three individual observations on the tiny checkpoint.
Each resumed request produced the same four greedy tokens as its cold
control. The public prompts differ between scenarios, and the processes
run sequentially. This validates the cache path only. Comparing the two
generation times would mix the hint with differences in prompts and
engine state.

## Reproduce the Linux ARM64 CPU run

Use Python 3.11 or 3.12 and the CPU build of vLLM 0.35.0 with LMCache
0.5.8 in the same environment. Both processes need the same IPC namespace.
For Docker, allocate sufficient shared memory with `--shm-size=2g` and
leave the management ports unpublished. The driver binds to loopback.

On Linux ARM64 the [vLLM release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
publishes a CPU wheel requiring glibc 2.39 or newer. The
[CPU dependencies](https://github.com/vllm-project/vllm/blob/v0.35.0/requirements/cpu.txt)
pin PyTorch 2.14.0+cpu. The local run used Debian trixie, Python 3.12.16,
three virtual CPUs, 3,500 MiB container RAM, `--shm-size=2g` and two
OpenMP threads. The tiny checkpoint was mounted read-only.

The [ARM64 package snapshot](../../requirements/cpu-cache-linux-arm64.txt)
reproduces this narrowly scoped CPU experiment. Use an isolated environment.
The pinned wheels have conflicting OpenTelemetry requirements. vLLM
requires API 1.45.1 or later and LMCache specifies at most 1.40.0.
The snapshot uses 1.46.2 and Prometheus exporter 0.67b2, outside LMCache's
declared range. It omits unneeded CUDA, cloud and media dependencies.
`--no-deps` installs the recorded set without resolving those extras.
Dependency checks will report these exceptions. The test exercises
text-only CPU inference and filesystem KV sharing. It establishes no
compatibility for telemetry exporters, GPUs or production deployments.

From the repository root, with `uv` installed and the Debian runtime
packages `libnuma1 numactl libgomp1 libtcmalloc-minimal4` available, run

```sh
uv venv --python 3.12 .tools/cpu-cache-env
. .tools/cpu-cache-env/bin/activate
uv pip install --no-cache --no-deps --torch-backend cpu -r requirements/cpu-cache-linux-arm64.txt
python -c 'from vllm import LLM; import lmcache.lmcache_native, lmcache.lmcache_fs'
```

### Upstream CPU build option

If you are building LMCache from source, follow its CPU setup and check
the exact resolved stack before running. The following commands assume
an activated virtual environment, build tools, Python headers, Git and
libnuma. The local results used the wheels above.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  'https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-manylinux_2_39_aarch64.whl'
git clone --branch v0.5.8 --depth 1 https://github.com/LMCache/LMCache.git /tmp/lmcache-0.5.8
(
  cd /tmp/lmcache-0.5.8
  MAX_JOBS=1 SETUPTOOLS_SCM_PRETEND_VERSION=0.5.8 \
    bash .github/scripts/install_lmcache_cpu.sh
)
python -c 'import lmcache.lmcache_native, lmcache.lmcache_fs, vllm'
```

The [LMCache CPU build](https://github.com/LMCache/LMCache/blob/v0.5.8/.github/scripts/install_lmcache_cpu.sh)
uses the installed PyTorch and creates an editable package. Keep that
checkout available. The [tagged CPU quickstart](https://github.com/LMCache/LMCache/blob/v0.5.8/docs/source/getting_started/quickstart.rst#L400-L409)
describes the `lmcache_driven` shared-memory transfer mode used here.

## Run the validation

Run from the KVCue repository root and use a new output directory each time.

```sh
make cpu-cache RUN=runs/cpu-cache
```

The default model is Qwen/Qwen3-0.6B at revision
`c1899de289a04d12100db370d81485cdf75e47ca`. The first run downloads
configuration and weights if the pinned snapshot is missing. Both
inference processes use the same local path offline. FP32 is the
default. Pass `--dtype bfloat16` to validate BF16 on a compatible CPU.

For a smaller local Qwen3 checkpoint, pass a directory containing
`config.json` and safetensors weights. Use at least 128 vocabulary
entries and 128 positions. The driver submits synthetic token IDs
directly and skips tokenizer initialization.

### Generate a tiny offline checkpoint

The [generator](../../scripts/serving/tiny_qwen.py) uses the separate
[CPU validation environment](cpu-transport.md). It initializes 1,443,328
FP32 parameters with seed 42, two layers, hidden size 256, four query
heads and two KV heads of dimension 64. Its vocabulary of 512 covers
every synthetic input ID (8–127). No model download or training is
required. The random weights test numerical agreement only.

```sh
.tools/validation-env/bin/python scripts/serving/tiny_qwen.py --out .tools/m7-tiny
```

Mount or copy that directory to `/models/tiny-qwen3` on the Linux
host. Run the following in the vLLM environment.

```sh
PYTHONPATH=src python3 scripts/serving/cpu_cache.py \
  --model /models/tiny-qwen3 --out runs/cpu-cache-tiny
```

### Run the tiny test from Apple Silicon

With Docker Desktop running and the tiny model generated above, use
this Linux ARM64 container instead of installing vLLM on macOS. Leave
the ports unpublished. The container downloads packages and exits
after writing its results. Allocate enough memory and disk for the
Python environment. The mounted source, package list and model are read-only.

```sh
mkdir -p runs
docker run --rm --shm-size=2g --cpus=3 --memory=3500m \
  -v "$PWD/src:/study/src:ro" \
  -v "$PWD/scripts/serving:/study/scripts/serving:ro" \
  -v "$PWD/requirements:/study/requirements:ro" \
  -v "$PWD/.tools/m7-tiny:/model:ro" -v "$PWD/runs:/study/runs" \
  -w /study -e PYTHONPATH=src -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
  python:3.12-slim-trixie sh -ec '
    apt-get update -qq
    apt-get install -y --no-install-recommends libnuma1 numactl libgomp1 libtcmalloc-minimal4
    python -m venv /opt/env
    . /opt/env/bin/activate
    python -m pip install --no-cache-dir uv==0.14.0
    uv pip install --no-cache --no-deps --torch-backend cpu -r requirements/cpu-cache-linux-arm64.txt
    python scripts/serving/cpu_cache.py --model /model --out runs/cpu-cache-tiny
  '
```

## What counts as a pass

The [launcher](../../scripts/serving/cpu_cache.py) checks the MP OpenAPI
schema and sets a 128 MiB L1 per server and a 64 MiB vLLM KV budget.
The [validation code](../../src/kvcue/serving/cpu_cache.py) disables local
vLLM prefix caching. Each request contains a 64-token prefix and a
four-token suffix. The source and target suffixes differ. Each prefix
is used in one scenario only.

1. The source generates from three cold prompts. The launcher waits
   for three nonempty [filesystem adapter](https://github.com/LMCache/LMCache/blob/v0.5.8/docs/source/mp/l2_storage/fs.rst)
   objects, shuts down the source server and starts a fresh target.
2. The model revision is part of every cache identity. For a local
   checkpoint the driver hashes the sorted file fingerprints. For a
   Hub model it uses the pinned commit. The connector adds that value
   to vLLM lookups and the HTTP client sends the same revision tag.
   The target runs a cold control for each scenario. A different cache
   salt selects a fresh namespace while keeping the exact target prompt.
   The cold request must report zero cached tokens.
3. Each resumed request must report exactly 64 cached tokens and match
   the four greedy output IDs of its cold control. The worker compares
   SHA-256 digests of these IDs. This checks output agreement on these
   prompts only.

| Target scenario | Additional evidence required |
| --- | --- |
| `demand` | Unsalted public lookup succeeds without a prefetch call |
| `prefetch` | A different revision misses one key, then the correct MP warm loads exactly one key before demand |
| `private` | A warm under a different tenant misses one key, demand in that tenant misses, and the original tenant still hits |

The synthetic salts test namespace separation. A production gateway
would also have to authenticate clients and authorize prefix sharing.

## Read the output

`source.json` and `target.json` record completed stages. Only a fully
successful run writes `report.json` with `passed: true`, package
versions, checkpoint fingerprints, published bytes and per-request
measurements. The temporary L2 is removed on exit. On failure check
the first exception and rerun with a fresh output directory.

- `generation_ms` covers the blocking vLLM generation call.
- `ttft_ms` uses the engine's first-token latency when available. A
  missing value is recorded as `null`.
- `warm_ms` covers prefetch submission through completion, including
  HTTP polling. The resumed request starts afterwards.

These are single observations on different prefixes. They cannot
establish a latency improvement, routing quality or GPU throughput.
The offline checks below use stand-in engine responses and run
without serving dependencies.

```sh
PYTHONPATH=src python3 -m pytest -q scripts/serving/test_cpu_cache.py
```
