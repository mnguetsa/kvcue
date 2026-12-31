# Quickstart

[Install KVCue](installation.md#install-from-github) with the `server` extra.
Try the offline demo, then choose **one** way to connect a vLLM worker.
Both start in shadow mode, so KVCue records its decisions without
requesting a warm-up.

| Setup | What KVCue learns | Choose this when |
| --- | --- | --- |
| A. HTTP metrics | Whether the worker has likely evicted a conversation | You want the simplest setup. No socket is needed. |
| B. KV events | How much of the conversation the worker still has in its GPU cache | You want per-conversation estimates or the event setup used in the [GPU streaming tests](benchmarking.md#a100-streaming-tests). |

[Connect a worker](#2-connect-one-worker) or [verify an existing socket](#verify-kv-events).

## 1. Compare smart and shadow modes

```sh
kvcue demo
kvcue demo --mode shadow
kvcue demo --mode off
```

The demo uses a synthetic 7,680-token history and an idle in-memory worker.
KVCue receives just the handle and a typing event, checks the simulated
cache and prints the worker choice, current estimate and final counters.

| Mode | Immediate decision | Final result | Reused tokens |
| --- | --- | --- | ---: |
| Smart (demo default) | `queued` | `completed` | 7,680 |
| Shadow (service default) | `queued` | `would_warm` | 0 |
| Off | `off` | No load check or warm-up | 0 |

## 2. Connect one worker

Use two terminals on a dedicated Linux staging machine under the same
user account. **Terminal 1** needs vLLM and a GPU. **Terminal 2** needs
the Python environment where you installed KVCue. These examples use
local ports `8000` and `8787` and an idle worker without a vLLM API key.

In **Terminal 2**, create `kvcue.toml` once. Skip this command if you
already ran it here. The example uses the generated `[workers.default]`
section and `mode = "shadow"`.

```sh
kvcue init
```

### Option A. HTTP metrics { #option-a-http-metrics }

Leave the two `kv_events_` lines commented out. In **Terminal 1**, start
the worker and leave it running.

```sh
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000 \
  --max-model-len 12288 --enable-prefix-caching --block-size 16 \
  --enable-prompt-tokens-details
```

Continue to [step 3](#3-start-the-service-in-shadow-mode). The
[default heuristic](automatic-residency.md#default-heuristic) uses elapsed
time and the amount of new work reported by this worker.

### Option B. KV events { #option-b-kv-events }

Use the [two terminals and generated configuration](#2-connect-one-worker)
from step 2. vLLM uses **ZeroMQ**, a messaging library, to announce
when it stores or removes cache blocks. KVCue listens on a private
local socket. The `server` extra includes the listener dependencies.
You need no separate message server. Your app still sends hints over HTTP.

In **Terminal 1**, create a private directory and print the two lines
that KVCue needs. The socket carries token IDs and tenant cache salts.
Keep the directory private and the event stream off public ports.

```sh
umask 077
kv_dir=$(mktemp -d /tmp/kvcue.XXXXXXXX)
kv_socket="ipc://${kv_dir:?}/worker.sock"
printf 'kv_events_endpoint = "%s"\nkv_events_topic = "kv"\n' "$kv_socket"
```

In **Terminal 2**, open `kvcue.toml`. Under `[workers.default]`, replace
the two commented `kv_events_` lines with the **two printed lines**.
The endpoint tells KVCue where to listen. The topic selects which messages
to read. Keep the `ipc:///` prefix and the exact topic `kv`. Save the file.

Back in **Terminal 1**, start vLLM in the same shell so it uses the
same socket. If you started option A, stop that worker first with Ctrl+C.

```sh
events=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"%s","topic":"kv"}' "${kv_socket:?}")
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000 \
  --max-model-len 12288 --enable-prefix-caching --block-size 16 \
  --enable-prompt-tokens-details --kv-events-config "$events"
```

For an existing deployment, see [socket permissions, topics and worker
requirements](automatic-residency.md#enable-kv-events) or
[connecting multiple workers](multi-worker.md#let-kvcue-choose).

## 3. Start the service in shadow mode

Wait for vLLM to finish loading. Use **Terminal 2** for the remaining
commands so they share the same temporary application token.

```sh
export KVCUE_APP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
kvcue check
```

Expect `Ready in shadow mode`. This confirms worker reachability.
For option A, `kvcue check --cache-metrics` also checks the HTTP metrics.
For option B, verify actual event delivery in [step 4B](#verify-kv-events).

```sh
kvcue serve &
KVCUE_PID=$!
```

Wait for startup on `127.0.0.1:8787`. Run **only the check for your setup**.

## 4. Register a history and send a hint

### 4A. Check the default heuristic { #verify-http-metrics }

This example registers a fresh history and sends a typing hint. A second
hint simulates a known miss to exercise the load check immediately.

```sh
python - <<'PY'
import os
import httpx

headers = {"Authorization": "Bearer " + os.environ["KVCUE_APP_TOKEN"]}
with httpx.Client(base_url="http://127.0.0.1:8787", headers=headers, trust_env=False) as api:
    history = {"token_ids": list(range(7680))}
    prefix = api.post("/v1/prefixes", json=history).raise_for_status().json()
    hint = {"handle": prefix["handle"], "event": "typing"}
    print(api.post("/v1/hints", json=hint).raise_for_status().json())
    # Diagnostic only. In an app, use zero exclusively for a known miss.
    simulated_miss = {**hint, "cached_tokens": 0}
    print(api.post("/v1/hints", json=simulated_miss).raise_for_status().json())
PY
```

With the default configuration the first hint returns `unknown_residency`.
The registration is too recent to infer eviction. The second returns
`queued` and schedules a load check. On an idle worker, the service
terminal should show these decisions.

```text
INFO mode=shadow event=typing tokens=7680 decision=unknown_residency
INFO mode=shadow event=typing tokens=7680 decision=would_warm
```

The heuristic normally needs at least 60 seconds and enough newly
computed tokens to fill the worker's GPU cache once. The explicit
`cached_tokens` value on the second hint bypasses automatic detection.
Continue to [step 5](#5-stop-or-proceed-to-staging).

### 4B. Verify the event socket { #verify-kv-events }

Run this block in **Terminal 2** after [starting KVCue](#3-start-the-service-in-shadow-mode).
It sends **one real inference request** to vLLM with a new 4,096-token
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

With the generated worker name, look for this line in Terminal 2.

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

## 5. Stop or proceed to staging

In **Terminal 2**, stop the test service.

```sh
kill "$KVCUE_PID"
unset KVCUE_APP_TOKEN
```

Stop the test worker with Ctrl+C in **Terminal 1**. For option B, remove
the temporary socket directory after both processes exit. If you create a
new directory later, update the endpoint in `kvcue.toml` too.

Before moving to `mode = "smart"`, [verify cache reuse and tenant isolation](verification.md)
on one staging worker. Then [run a multi-turn chat](recipes.md#multi-turn-chat-with-vllm)
or [connect your frontend](recipes.md#frontend-integration).
Keep handles and salts on your backend and always send real messages
without waiting for a hint.
