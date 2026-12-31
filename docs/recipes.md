# KVCue recipes

Use a typing or resume event to prepare an earlier prompt while the user
composes a follow-up. Your application still sends the actual message through
its [normal inference route](architecture.md), even if hint delivery fails.

## Multi-turn chat with vLLM

Run [the chat example](https://github.com/mnguetsa/kvcue/blob/main/examples/chat_vllm.py)
from a [checkout](installation.md#install-from-a-checkout). It uses the SDK
directly. Each run sends two real follow-ups to one vLLM worker. Smart
mode can also send a one-token warm-up.

On an isolated staging worker with vLLM installed, start a model with room
for the long synthetic conversation.

```sh
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --max-model-len 12288 \
  --enable-prefix-caching --enable-prompt-tokens-details --block-size 16
```

In the KVCue environment, [verify cache reuse and tenant isolation](verification.md)
first. The example uses the same worker environment variables as the probe.
It also needs access to the worker’s `/tokenize` endpoint.

```sh
python examples/chat_vllm.py --mode shadow
python examples/chat_vllm.py --mode smart --lead-ms 1000
```

1. **Resume a saved chat.** Each run uses a fresh tenant salt. The imported
   prompt is cold under that salt, so the gateway can safely report zero
   cached tokens without flushing the worker. The worker applies its chat
   template and returns the token IDs.
2. **Send a follow-up.** The script simulates typing for the lead time and
   then submits the message to the same worker with the same salt. An idle
   worker can rebuild the prefix in smart mode. Shadow mode only records
   the decision.
3. **Continue the conversation.** The next hint omits the cache estimate.
   The example registers a fresh history immediately before that hint,
   so the default heuristic has too little evidence and returns
   `unknown_residency`. Ordinary inference may still reuse cached blocks.

Compare the **first** follow-up across runs. `shared_tokens` counts matching
prefix tokens in complete blocks. `cached_tokens` comes from vLLM’s usage report for the real
request. Check it alongside `outcome` and `warm_before_send` to see whether
preparation finished in time and the worker reused the prefix. A completed
warm-up alone cannot establish a hit. For latency comparisons under load,
follow the [benchmarking guide](benchmarking.md#test-your-deployment).

To compare event-based estimates on both turns, start vLLM with
[KV events enabled](automatic-residency.md) and pass
`--kv-events-endpoint ipc:///run/kvcue/worker-a.sock` to the script.
Both hints then contain only the handle and event. Compare
`placement_at_send` with the real follow-up's `cached_tokens`.

## Frontend integration

The browser sends only a conversation ID and an event to **your application's**
`POST /api/chat/activity` route. Implement this route with your existing
session and CSRF protection. Keep the draft in the browser until submission.
Keep KVCue credentials, handles, cache salts and token IDs on the server.

This example assumes a `<form id="chat">` with a `name="message"` field.
Supply the current `conversationId` and `csrfToken` from your app. The first
nonempty input sends `typing`. Further keystrokes in that draft send nothing.
Clearing the draft sends `cancel`. Your submit handler can send immediately.

```js
function bindChatHints(form, conversationId, csrfToken, reopened = false) {
  const input = form.elements.namedItem("message");
  const listeners = new AbortController();
  const options = { signal: listeners.signal };
  let lastHint = null;

  function notify(event) {
    if (event === lastHint) return;
    lastHint = event === "cancel" ? null : event;
    void fetch("/api/chat/activity", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": csrfToken },
      body: JSON.stringify({ conversationId, event }),
    }).catch(() => {}); // Hints are optional. Message delivery is independent.
  }

  if (reopened) notify("resume");
  input.addEventListener("input", () => {
    if (input.value.trim()) notify("typing");
    else if (lastHint) notify("cancel");
  }, options);
  form.addEventListener("submit", () => { lastHint = null; }, options);

  return () => {
    listeners.abort();
    if (lastHint) notify("cancel");
  };
}

// Pass true to send a resume hint when reopening a conversation.
const form = document.querySelector("#chat");
const unbind = bindChatHints(form, conversationId, csrfToken, true);
// Call unbind() before switching conversations or removing the form.
```

## Connect the gateway

Register the exact prompt token IDs. Include a worker name to pin
the target. Keep the handle and tenant salt with the authenticated
conversation on the server. Match the model, chat template and tokenizer
across preparation and inference.

- **SDK.** Get `cue.cache_salt(tenant)` before the first inference. Register
  the completed prompt with `cue.register()` after the turn.
- **HTTP.** `POST /v1/prefixes` returns the tenant salt. To share the
  first request’s cache, register its tokenized prompt before sending
  it and include the returned salt on inference. Only enable hints after
  the turn completes. If registering later, keep your normal isolation on
  the first request and expect a cold prefix when switching salts.

For each activity event, verify the session and conversation ownership before
looking up the current handle. Ignore events for conversations with no handle.
Choose either the [HTTP service](api.md) or the embedded [Python SDK](#python-sdk).

| Browser event | Gateway action |
| --- | --- |
| `resume` or `typing` | Send `POST /v1/hints` with the current handle and event. |
| `cancel` | Send `POST /v1/cancel` with just the handle. Cancellation is best effort. |
| Other event | Ignore it unless your gateway and KVCue both allow it. |

The complete hint can be `{"handle":"<returned-handle>","event":"typing"}`.
For the [default heuristic](automatic-residency.md), register the history
when the turn finishes and keep the handle until the history changes.
Registering again at every keystroke resets the observation window.
With KV events, your gateway can also read
[the selected worker](api.md#read-a-worker-recommendation) while the user types.
Use `cached_tokens=0` only for a known miss.

The `kvcue init` template allows both `resume` and `typing` in shadow mode.
The SDK defaults to `typing` alone. The example below enables both.
A second hint during the same handle's cooldown can return `duplicate`.

On Send, pass the tenant's `cache_salt` with the normal inference request.
Reuse requires a matching prefix on the chosen worker. If routing changes
or KVCue becomes unavailable, preserve the application's usual isolation
policy and continue serving the user.

## Python SDK

Use one controller per application event loop. This self-contained shadow
example assumes the local worker from the [quickstart](quickstart.md).
It simulates a known miss and checks worker load without asking vLLM to
generate any tokens.

```python
import asyncio

from kvcue import KVCue, Settings, VLLMBackend


async def main():
    worker = VLLMBackend("http://127.0.0.1:8000", "Qwen/Qwen3-0.6B")
    settings = Settings(mode="shadow", allowed_hints=("typing", "resume"))
    async with KVCue({"default": worker}, settings=settings, on_decision=print) as cue:
        tenant = "demo"
        prompt_ids = list(range(7680))  # Synthetic history for this example
        handle = cue.register(tenant, prompt_ids, worker="default")
        decision = cue.hint(tenant, handle, event="typing", cached_tokens=0, lead_ms=1000)
        print(decision)
        await cue.drain()  # Wait only in tests or diagnostics
        print(cue.metrics(tenant))
        cue.forget(tenant, handle)


asyncio.run(main())
```

Expect `queued` followed by a final decision such as `would_warm` or `busy`.
The optional `on_decision` callback runs synchronously on the event loop, so
keep it fast. [Decision logs and metrics](monitoring.md) explain the outcomes.

For a running gateway, keep the controller alive across turns.

- Pass `cue.cache_salt(tenant)` to vLLM on the first and subsequent requests.
- Call `cue.cancel(tenant, handle)` when the user stops composing.
- Call `cue.forget(tenant, handle)` when the history changes or the session
  ends. This drops KVCue's reference. The engine manages its own KV lifetime.
- If registration hits a capacity limit, skip the hint for that turn. Never
  wait for `drain()` on the message path. Use the async context manager or
  call `await cue.aclose()` at shutdown.
