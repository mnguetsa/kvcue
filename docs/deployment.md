# Production deployment

Run KVCue as a private service beside your application gateway. Keep the
normal inference route independent so users can still send messages during
a KVCue restart or outage. Start with a **shadow deployment** and validate
the release candidate on your own workers before enabling live preparation.

For two or more vLLM workers, see [multi-worker deployment](multi-worker.md)
to configure direct endpoints and coordinate worker selection with your router.

## Prepare the gateway and workers

1. Follow the [quickstart](quickstart.md) to create `kvcue.toml` with `kvcue init`.
   Leave `mode = "shadow"` for the first rollout.
2. Set each worker’s `base_url` to a direct HTTPS origin reachable from KVCue.
   Plain HTTP works only on loopback. Inside a container, `127.0.0.1` refers
   to that container. Match the vLLM model and cache block size, enable prefix
   caching and allow KVCue to reach `/health`, `/metrics` and `/v1/completions`.
3. Give each tenant a distinct application bearer token. Put environment
   variable names in the [configuration](configuration.md) and inject values
   from your secret manager. Keep worker and monitoring credentials separate.
4. Have the gateway verify conversation ownership and keep handles, token IDs
   and salts private. For reuse, route the follow-up to the prepared worker
   with the same token prefix and tenant salt. If KVCue is down, preserve
   tenant isolation and skip the hint. See the [architecture](architecture.md)
   and [vLLM security guidance](https://docs.vllm.ai/en/stable/usage/security/).

The [default heuristic](automatic-residency.md) uses the worker's HTTP
metrics. Keep the worker URL stable and allow KVCue to read cache capacity
and computed prompt-token counters. For multiple workers without events,
pin each history to a target or use a default worker. To disable the
heuristic, set `heuristic_enabled = false` under `[settings]`.

For optional KV events, run KVCue on the workers' host. Mount their
private IPC socket directory into the KVCue container and restrict
access to the service identities. Match each socket to its direct worker
URL. The examples below use HTTP only. Verify event delivery separately
from readiness before relying on worker recommendations.

## Docker

From the [repository](https://github.com/mnguetsa/kvcue) root, build a tested
revision. The image runs as UID 65532 and reads `/etc/kvcue/config.toml`.
Ensure that UID can read the mounted file. For a local pilot, export
`KVCUE_APP_TOKEN` in your shell and give the same value to your gateway.
Pass any additional configured variables with one `-e NAME` per variable.

```sh
docker build -t kvcue:local .
docker run --rm --name kvcue --read-only --cap-drop=ALL \
  -p 127.0.0.1:8787:8787 \
  -e KVCUE_APP_TOKEN \
  -v "$PWD/kvcue.toml:/etc/kvcue/config.toml:ro" \
  kvcue:local
```

In another terminal, check the process and then the workers.

```sh
curl -fsS http://127.0.0.1:8787/healthz
curl -fsS http://127.0.0.1:8787/readyz
```

Both should return `ok`. The image health check follows the internal
`serve --port` on IPv4 loopback. Keep the image entrypoint and change
the host side of `-p` when only the external port needs to change.
A `503` from `/readyz` means KVCue could not
confirm readiness. Check the worker URL, TLS, credentials and timeout.
In `off` mode readiness skips the worker probes. Keep both unauthenticated
endpoints on the private network.

When using the metrics heuristic, also run
`docker exec kvcue kvcue check --config /etc/kvcue/config.toml --cache-metrics`
in shadow or smart mode. See [how to verify turnover metrics](automatic-residency.md#check-the-metrics).

## Kubernetes

The [example manifest](https://github.com/mnguetsa/kvcue/blob/main/examples/kubernetes.yaml)
defines a single CPU-only controller, a ClusterIP Service and a NetworkPolicy.
Before applying it in the gateway’s namespace, complete these steps.

1. Push the tested image to your registry and replace the example image
   reference with its immutable digest.
2. Provision Secret `kvcue-app` with key `token` for `KVCUE_APP_TOKEN`.
   If you enable `VLLM_API_KEY` or `KVCUE_METRICS_TOKEN`, add their
   environment variables to the Deployment using separate Secret references.
3. Match the gateway’s pod label to `app: inference-gateway` or update
   the ingress selector. Verify that the cluster enforces
   [NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/).
   Set up private TLS termination or mesh mTLS for traffic to KVCue.

```sh
kubectl create configmap kvcue-config --from-file=config.toml=kvcue.toml \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f examples/kubernetes.yaml
kubectl rollout status deployment/kvcue
```

The Service address is `kvcue:8787`. Check decisions with
`kubectl logs deployment/kvcue`. After changing a ConfigMap or Secret,
run `kubectl rollout restart deployment/kvcue` and check rollout status again.

## Scale and restart

Each process holds its own handles, salts, quotas, timing estimates and
cache observations in memory. A restart invalidates that state. Re-register
active histories and refresh the gateway’s handle and salt together.
For more capacity, assign each gateway shard a stable controller and a
disjoint set of workers. Avoid randomly distributing related requests
across independent replicas.

## Rollout and rollback

1. In shadow mode, exercise the [HTTP API](api.md) and check
   [decisions](monitoring.md) such as `would_warm` and `busy`.
2. [Verify cache reuse and tenant isolation](verification.md) on a staging
   worker. Enable `smart` on a small cohort with verified cache misses.
3. [Compare time to first token](benchmarking.md#test-your-deployment),
   p95 for unhinted traffic, throughput and GPU cost against a cohort with
   hints disabled under the same routing policy.

If latency or cost regresses, stop emitting hints immediately. Set
`mode = "off"` and restart the controller. To roll back a release, restore
the tested image and its matching configuration together.
