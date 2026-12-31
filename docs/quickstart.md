# Quickstart

[Install KVCue](installation.md) first. You can try the admission policy
offline, then send a hint to a service connected to a vLLM worker.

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

For a live service, install the `server` extra and choose a direct vLLM worker.
To let KVCue estimate cached tokens, follow [automatic cache detection](automatic-residency.md).
The steps below test the HTTP service without an event stream.
On a dedicated staging machine with vLLM and a GPU already available, you
can start a worker in its own terminal.

```sh
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --enable-prefix-caching \
  --enable-prompt-tokens-details --block-size 16
```

In the KVCue environment, generate a configuration once. Skip this step if
you already ran `kvcue init` in the same directory.

```sh
kvcue init
```

The template targets `http://127.0.0.1:8000` and `Qwen/Qwen3-0.6B`.
If your worker differs, update `[workers.default]` in `kvcue.toml`. Use
HTTPS beyond loopback. Keep the model name, tokenizer and block size
consistent. [Review the worker requirements](verification.md).

## 3. Start the service in shadow mode

Use the same shell for this step and the next. The generated application
credential is for a local test. Supply deployment credentials through
your secret manager.

```sh
export KVCUE_APP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
kvcue check
kvcue serve &
KVCUE_PID=$!
```

Expect `Ready in shadow mode` and a listener on `127.0.0.1:8787`.
Wait for startup to finish before sending the request.

## 4. Register a history and send a hint

The following example declares a **known cache miss** for a synthetic
prompt. Omit `cached_tokens` with automatic detection. Without events
or an estimate, the default policy skips preparation.

```sh
python - <<'PY'
import os
import httpx

headers = {"Authorization": "Bearer " + os.environ["KVCUE_APP_TOKEN"]}
with httpx.Client(base_url="http://127.0.0.1:8787", headers=headers, trust_env=False) as api:
    history = {"token_ids": list(range(7680))}
    prefix = api.post("/v1/prefixes", json=history).raise_for_status().json()
    hint = {"handle": prefix["handle"], "event": "typing", "cached_tokens": 0}
    print(api.post("/v1/hints", json=hint).raise_for_status().json())
PY
```

A `queued` response schedules a load check. On an idle worker, the
service terminal should then show the final decision.

```text
INFO mode=shadow event=typing tokens=7680 decision=would_warm
```

If the worker is occupied or KVCue cannot read its load, expect `busy`.
See [troubleshooting](troubleshooting.md) for other decisions. Keep
the handle and the returned cache salt in trusted server state.

## 5. Stop or proceed to staging

```sh
kill "$KVCUE_PID"
```

Before moving to `mode = "smart"`, [verify cache reuse and tenant isolation](verification.md)
on one staging worker. Then [run a multi-turn chat](recipes.md#multi-turn-chat-with-vllm)
or [connect your frontend](recipes.md#frontend-integration).
Production requests should always proceed independently of hint delivery.
