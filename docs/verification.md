# Verify vLLM cache reuse

Before enabling smart mode, check that a follow-up reuses the prepared
prefix on the same worker and that a second tenant gets zero cached tokens.
Plain [`kvcue check`](cli.md#check) verifies worker reachability. Add
`--cache-metrics` to validate the signals used by the eviction heuristic.

If your service is already running with KV events, you can
[check event delivery](#verify-kv-events) without a repository checkout.
Run the other examples from a [repository checkout](installation.md#install-from-a-checkout)
with KVCue installed. For release testing, use the [full system test](#full-system-test).

## Prepare one staging worker

Use an isolated, idle vLLM replica. The probe sends **three real completion
requests** on a successful run. On a host with vLLM installed, start the
worker with prefix caching, token usage details and 16-token blocks.

```sh
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 \
  --enable-prefix-caching --enable-prompt-tokens-details --block-size 16
```

Wait for startup. In the shell where you will run the
[probe](https://github.com/mnguetsa/kvcue/blob/main/examples/verify_vllm.py),
check the environment variables below. The defaults match the command above.

| Variable | Default | When to set it |
| --- | --- | --- |
| `VLLM_BASE_URL` | `http://127.0.0.1:8000` | Supply a direct worker origin for a different endpoint. Use HTTPS outside loopback. |
| `VLLM_MODEL` | `Qwen/Qwen3-0.6B` | Match the served model name. The model must accept token IDs up to 1511. |
| `VLLM_API_KEY` | Unset | Inject the worker credential if required. |

## Run the probe

```sh
python examples/verify_vllm.py
```

The script lowers the smart admission thresholds to 512 tokens for this
test. It checks worker health and load, then prepares a synthetic prefix
for tenant `alpha`. The next two requests use that prefix with a different
suffix. The script checks `usage.prompt_tokens_details.cached_tokens`,
first with the same tenant salt and then with tenant `beta`’s salt.

```text
PASS — Same tenant reused 512 tokens. Other tenant reused 0.
```

A failure exits with status `1`. If the second tenant reuses any tokens,
pause rollout and check that the worker honors `cache_salt`. For missing
usage details or partial hits, see [troubleshooting](troubleshooting.md).

After a pass, repeat the check through your [gateway](recipes.md) with
synthetic conversations. Verify worker affinity, tokenization and salt
handling in the actual request path. Measure latency separately using the
[benchmarking guide](benchmarking.md).

## Optional KV event check { #verify-kv-events }

Use the [local event setup](quickstart.md#option-b-kv-events) with
KVCue in shadow mode on port `8787` and an idle Qwen3-0.6B worker on
port `8000`. Run this in the shell where you started KVCue so it
shares `KVCUE_APP_TOKEN`. This example assumes vLLM needs no API key.

The check sends **one real inference request** to vLLM with a new 4,096-token
history and one extra token. It then asks KVCue how much of that history
is cached. The hint contains only the handle and `typing`.

```sh
python - <<'PY'
import os
import secrets
import time
import httpx

auth = {"Authorization": "Bearer " + os.environ["KVCUE_APP_TOKEN"]}
ids = [1000 + secrets.randbelow(30000) for _ in range(4096)]
with httpx.Client(base_url="http://127.0.0.1:8787", headers=auth, trust_env=False) as api:
    api.get("/readyz").raise_for_status()
    time.sleep(0.5)  # Give the subscriber time to connect.
    prefix = api.post("/v1/prefixes", json={"token_ids": ids}).raise_for_status().json()
    ref = {"handle": prefix["handle"]}
    try:
        prompt = {"model": "Qwen/Qwen3-0.6B", "prompt": ids + [1], "max_tokens": 1,
                  "cache_salt": prefix["cache_salt"], "add_special_tokens": False}
        httpx.post("http://127.0.0.1:8000/v1/completions", json=prompt,
                   timeout=60, trust_env=False).raise_for_status()
        time.sleep(0.25)  # Allow the worker to publish the new blocks.
        hint = api.post("/v1/hints", json={**ref, "event": "typing"}).raise_for_status()
        if hint.json()["decision"] != "queued":
            raise SystemExit(hint.json()["decision"])
        end = time.monotonic() + 3
        while time.monotonic() < end:
            r = api.post("/v1/placement", json=ref).raise_for_status()
            if r.status_code == 200 and r.json()["cached_tokens"] == len(ids):
                print("PASS", r.json()["worker"], len(ids), "cached tokens")
                break
            time.sleep(0.1)
        else:
            raise SystemExit("No full match. Check the socket, topic and worker load.")
    finally:
        api.post("/v1/forget", json=ref).raise_for_status()
PY
```

With the generated worker name, expect this output.

```text
PASS default 4096 cached tokens
```

Only KV events can produce this [placement](api.md#read-a-worker-recommendation).
A `resident_or_short` log is expected because the history is already
cached. `queued` alone means KVCue scheduled a check.

If you see `No full match`, compare the socket path and topic on both
sides, check that the worker is idle, then rerun the **whole block**.
A new prompt creates fresh events. See [socket troubleshooting](troubleshooting.md#kv-event-delivery)
and [what happens when events stop](automatic-residency.md#if-events-stop).

## Optional CPU check

The [CPU example](https://github.com/mnguetsa/kvcue/blob/main/examples/cpu_cache.py)
uses a tiny, randomly initialized Qwen3 model. Install the tested dependencies
in a separate virtual environment from vLLM. Once installed, the check needs
no network, model download or GPU.

```sh
python -m pip install . 'torch==2.9.1' 'transformers==4.57.3'
python examples/cpu_cache.py
```

```text
Same tenant reused 32 tokens. Other tenant reused 0.
Logits agree within tolerance. The next token matches.
```

This compares a cached forward pass with full recomputation using a local
test backend. Use the staging probe above to check vLLM itself.

## Full system test

!!! warning "Use two dedicated staging GPUs"
    The suite intentionally fills both KV caches, evicts histories, runs
    concurrent requests and triggers errors. Keep production traffic off
    these workers. Use synthetic data and throwaway credentials.

The [suite runner](https://github.com/mnguetsa/kvcue/blob/main/tools/live_system.py)
starts temporary KVCue services on loopback. It uses the installed package,
two authenticated vLLM workers and a real Chromium session. Set aside at
least a few minutes after the model has loaded. One check waits for a
full minute to test the default observation window and rate limit.

### Start two workers

Use one Linux host, two free GPUs and a vLLM environment. These commands
match the tested model and cache size. Run them in Bash, from a private
shell with the same user for all processes. Keep the worker key and event
directory private. Do not enable shell tracing.

```sh
umask 077
export LIVE_IPC_DIR="$(mktemp -d)"
export LIVE_WORKER_PORT=8000
export VLLM_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
workers=()
for i in 0 1; do
  events=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"ipc://%s/w%d.sock","topic":"kv"}' "$LIVE_IPC_DIR" "$i")
  CUDA_VISIBLE_DEVICES="$i" vllm serve Qwen/Qwen3-0.6B \
    --host 127.0.0.1 --port "$((LIVE_WORKER_PORT+i))" \
    --served-model-name Qwen/Qwen3-0.6B --enable-prefix-caching \
    --block-size 16 --enable-prompt-tokens-details --max-model-len 33024 \
    --max-num-seqs 16 --kv-cache-memory-bytes 5368709120 \
    --kv-events-config "$events" --disable-uvicorn-access-log \
    >"$LIVE_IPC_DIR/worker-$i.log" 2>&1 &
  workers+=("$!")
done
```

Wait for both workers to finish loading. Confirm each `/health` endpoint
returns HTTP 200 and each unauthenticated `/v1/models` request returns
401. If either check fails, inspect the private startup logs.

### Test the wheel

From the repository root in the same shell, use a separate virtual
environment for the client. Supply a freshly built wheel from
`make build`. Chromium needs its Linux system libraries installed.

```sh
python -m venv .tools/live-client
client=.tools/live-client/bin/python
"$client" -m pip install 'dist/kvcue-0.2.0rc2-py3-none-any.whl[server]' playwright
"$client" -m playwright install chromium
"$client" tools/live_system.py --staging
```

The command prints the private `runs/live-…` directory and returns a
nonzero status if any probe fails. Each report covers a separate path.

| Report | What to verify |
| --- | --- |
| `live_sdk.json` | All four modes, admission thresholds, learned timing, quotas, expiry, cancellation and tenant isolation |
| `live_service.json` | CLI, authenticated HTTP routes, all final decisions, logging, Prometheus, restart and injected unavailable or stalled workers |
| `live_chat.json` | The [browser recipe](recipes.md), a test app backend, resume, typing, cancellation, draft privacy and successful Send during a hint outage |
| `live_stream.json` | Four paired trials after eviction with a concurrent stream, measured cache hits and time to first visible text |
| `live_cache.json` | Two real event feeds, partial eviction, placement, pinned and busy workers |
| `live_fallback.json` | Quiet versus busy cache history, missing socket, wrong topic, stale or full index, custom thresholds and quota recovery |

Inspect the final counters and vLLM's measured cache hits. A successful
admission alone proves neither reuse nor a latency benefit. The streaming
probe uses four pairs as a smoke test. To compare default and tuned
admission, [repeat the history-length sweep](benchmarking.md#repeat-the-history-length-sweep).
Measure latency on [representative traffic](benchmarking.md)
before expanding a deployment. Test the actual [container or Kubernetes
deployment](deployment.md) separately.

When finished, stop the two workers started above, even if a probe failed.

```sh
kill -TERM "${workers[@]}"
wait
unset VLLM_API_KEY
```

Remove the private temporary directory after reviewing the logs. Shut down
any rented host through its provider when the work is complete.
