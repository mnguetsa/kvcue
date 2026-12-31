# KVCue recipes

Use a typing or resume event to prepare an earlier prompt while the user
composes a follow-up. Your application still sends the actual message through
its [normal inference route](architecture.md), even if hint delivery fails.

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

After each completed turn, register the exact prompt token IDs with the
chosen worker name via `POST /v1/prefixes` or `cue.register()`.
Associate the handle and salt with the authenticated
conversation on the server. Use the same model, chat template and tokenizer
for preparation and inference.

For each activity event, verify the session and conversation ownership before
looking up the current handle. Ignore events for conversations with no handle.
Choose either the [HTTP service](api.md) or the embedded [Python SDK](#python-sdk).

| Browser event | Gateway action |
| --- | --- |
| `resume` or `typing` | Send `POST /v1/hints` with the handle, event and server estimates of `cached_tokens` and `lead_ms`. |
| `cancel` | Send `POST /v1/cancel` with just the handle. Cancellation is best effort. |
| Other event | Ignore it unless your gateway and KVCue both allow it. |

Use `cached_tokens=0` only for a known miss. Omit the field for unknown
residency. The default [admission policy](configuration.md) skips such hints.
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
