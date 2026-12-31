# Running the two-GPU serving stack

This is a launch recipe for the [paired experiment](shared-hardware.md). The
command builder, configuration checks and teardown have offline tests.
Running the GPU images and validating real KV transfers requires an
approved Linux GPU machine. No machine is provisioned by these scripts.

## Host requirements

Use an isolated, single-user host with two dedicated NVIDIA GPUs at
indices 0 and 1, BF16 support, compatible drivers, NVIDIA Container
Toolkit, a local Docker Engine 28+ daemon, Make and Python 3.11+. Allow
room for the NVIDIA runtime image, roughly 1.5 GB of model weights, two
2 GiB pinned host pools and up to 8 GiB of shared RAM-backed files,
in addition to inference and operating system memory. GPU utilization
is set to 65% per device. Check actual free memory before the run.

Use a trusted host with no unrelated workloads on the Docker bridge.
The [loopback port bindings](https://docs.docker.com/engine/network/port-publishing/)
limit host publication to 127.0.0.1. The services inside the container
have no authentication. Do not expose them through a public proxy.
Only use the synthetic workload. Keep any host access credentials out
of the repository and out of the serving container.

## Prepare and launch

From the repository root, inspect commands offline on any machine.

```sh
python3 scripts/serving/stack.py plan
make serving-plan ARGS="--out runs/deployment-plan"
```

On an approved host, verify the devices, then download the image and
model once. Setup uses the public NVIDIA registry and Hugging Face.
The launcher verifies the package versions and the weights checksum.
It keeps a separate model cache in `.tools/serving-hub`.

```sh
nvidia-smi
make setup-serving
make serving-check
make serving-study ARGS="--out runs/gpu-smoke --requests 24 --seeds 67"
make serving-report RUN=runs/gpu-smoke
```

The smoke run exercises both scenarios and all four arms. It is too
small for a tail-latency claim. After a successful smoke test, use the
[study runbook](../runbook.md) for the actual comparison. Each arm starts a
new container with the model cache mounted read-only and model downloads
disabled. The study checks the same local image ID across arms. The
container's RAM-backed L2, L1 pools, GPU caches and file-based discovery
state disappear at shutdown. Repeat runs require new output paths.

On the two-A100 host the eight smoke runs took about 13 minutes and
the 24 full runs took about 46 minutes, excluding initial setup. Each
run includes loading both engines, registering both workers, checking
isolation, priming the cache, replaying demand and draining the queue.
Allow extra time for downloads, troubleshooting and copying the results.

To investigate one stack manually, use these commands outside a study.
Replace `shared` with `local` for the GPU-only baseline. Use `private`
for two independent host caches with no L2 adapter or shared mount.
Follow the [worker-local runbook](runbook.md#worker-local-hardware-validation)
for that experiment.

```sh
python3 scripts/serving/stack.py start shared
docker logs --tail 40 kvcue-serving
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8080/status
curl -fsS http://127.0.0.1:8081/status
python3 scripts/serving/stack.py stop
```

The starter waits up to 600 seconds for both workers and verifies their
metrics labels. In shared mode it also checks each MP server's registered
GPU context, model, world size, chunk size and prefetch route. The
[study probes](../../src/kvcue/serving/probes.py) separately exercise real
requests. A server reporting a healthy status does not establish reuse.

## Pinned configuration

| Component | Settings |
| --- | --- |
| [Dynamo image](https://docs.nvidia.com/dynamo/) | `nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0` with vLLM 0.35.0 and [LMCache 0.5.8](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/container/deps/requirements.vllm.txt) |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Revision `c1899de289a04d12100db370d81485cdf75e47ca`, BF16, TP1, 8,192-token context |
| [KV router](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/examples/backends/vllm/launch/agg_router.sh) | Frontend on 8000, file discovery, two workers with prefix caching, independent ZMQ event ports 20080 and 20081 |
| Worker 0 and worker 1 | Eight sequences each, 16-token blocks, system metrics on 8090 and 8091 |
| [LMCache MP](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/examples/backends/vllm/launch/agg_lmcache_mp.sh) | Separate TP1 servers and L1 pools, HTTP on 8080 and 8081, internal connector ports 5555 and 5556, 256-token chunks |
| [Shared L2](https://github.com/LMCache/LMCache/blob/v0.5.8/docs/source/mp/l2_storage/index.rst) | Filesystem adapter with `shared=true` on one bounded 8 GiB tmpfs |

The frontend serves `Qwen/Qwen3-0.6B`. Both engines open the same
read-only snapshot through `/tmp/qwen3-0.6b` inside each fresh container.
LMCache uses that short engine path as its model name. Prefetch requests
send the path and the full revision tag. The original snapshot path,
chunk identifier and revision together exceeded the filesystem's
255-byte filename limit on the A100 host. A successful inference can
still leave shared storage empty. Check for `File name too long` in
the container log if a public probe fails.

The two internal connector ports pair the workers with their own LMCache
servers. The worker's [Prometheus label](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/components/src/dynamo/common/utils/prometheus.py)
is hexadecimal. KVCue converts it to the decimal instance ID used by
Dynamo. The separate `vllm:lmcache_mp_*` series have their own process
identifiers. The driver excludes those identifiers when discovering
the two inference workers. LMCache's [MP counters](https://github.com/LMCache/LMCache/blob/v0.5.8/docs/source/mp/observability/index.rst)
can appear only after a transfer. The filesystem tier measures local
sharing. It cannot characterize network latency or NVMe behavior.

## Failure and cleanup

- If setup fails, check runtime image access, the CUDA driver, free
  storage and available device memory. Keep the same pins across arms.
- If startup fails, inspect the container logs during initialization.
  Check for ports already in use, pinned-memory failures, a connector
  mismatch or an incompatible [MP schema](https://github.com/LMCache/LMCache/blob/v0.5.8/docs/source/mp/http_api.rst).
  Failed startup attempts are stopped and their temporary cache is lost.
- On the A100 host the image logged optional `torchcodec` import
  failures while starting text-only workers. All workers reached
  readiness and passed the token and cache probes. Investigate any
  worker exit or missing model separately.
- The study stops the exact container it started. If the driver is
  interrupted, use `python3 scripts/serving/stack.py stop` to stop only
  the named, labeled experiment container. The runtime also exits on a
  worker failure or after two hours per container. Check `docker ps` to
  confirm shutdown. A stopped container leaves the host and any billing
  for that host running.
