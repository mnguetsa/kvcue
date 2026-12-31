# FAQ

[简体中文](faq-zh.md)

## When can KVCue reduce the wait after Send?

A user returns to a long conversation, the worker has evicted much of
the history, and a typing event gives an idle worker time to rebuild it.
The next request must reuse that prefix before it gets evicted again.
The [streaming tests on 2x NVIDIA A100 GPUs](benchmarking.md#a100-streaming-tests) used
fully evicted histories. Default smart mode prepared the 4,096- and
7,680-token histories. Preparing the 2,048-token histories required
lowering [both token thresholds](configuration.md). Expect less benefit
when most tokens are still cached.

## What does a hint cost?

An admitted warm-up requests one output token, but the worker still has
to process the missing history. An abandoned draft can waste GPU time
and displace useful cache entries. [Compare against hints off](benchmarking.md)
with the same routing policy. Track GPU cost and p95 first-token latency
for requests without hints as well as the gains for hinted requests.

## Can I try it without a GPU?

Yes. After [installation](installation.md), run `kvcue demo` for an
in-memory example. The [quickstart](quickstart.md) also covers the
service, which starts in `shadow` mode with the generated configuration.
It checks worker load and records `would_warm` without requesting generation.

## Why did smart mode skip a long conversation?

By default, `smart` requires at least 4,096 history tokens, at least
4,096 missing tokens and at least half the history missing. Even a
32,768-token history with 8,192 missing tokens fails the last check.
A busy worker, short lead time or a [configured limit](configuration.md)
can also prevent preparation.

## What if I cannot tell how much history is cached?

Send just the handle and event. With a known vLLM worker, the
[default heuristic](automatic-residency.md) uses elapsed time and the
amount of new prompt processing to judge whether eviction is likely.
With too little evidence, KVCue skips preparation with `unknown_residency`.
Enable KV events for a per-worker token estimate and an idle worker
recommendation. Use `cached_tokens=0` only for a known miss.

## Does the browser send the draft?

The [frontend example](recipes.md#frontend-integration) sends only a
conversation ID and event to your gateway. The gateway checks ownership
and registers prior token IDs with KVCue. Treat those IDs as sensitive
conversation data. Keep credentials, handles and cache salts on the server.

## What happens if the user stops typing?

Use [`POST /v1/cancel`](api.md) to request cancellation and keep the
handle. The default 15-second cooldown still applies. Use `POST /v1/forget`
to remove the registration too. The worker may already have started work
and controls eviction of its own cache.

## Do I need Dynamo or LMCache?

Both are optional. The built-in connector talks directly to a vLLM worker
with prefix caching enabled. Dynamo can route normal requests and LMCache
can provide KV storage. For [cache reuse](architecture.md), the next
request needs the same worker, token prefix and tenant salt.

## How do I know the next request used the cache?

`queued` schedules a check. A [final decision](monitoring.md) of
`completed` means the warm-up finished. Inspect the actual follow-up's
cached-token count on the worker to confirm reuse. Send the user's
message immediately, even while the check is pending.

## Can I run multiple controllers?

Keep each conversation's registrations, hints and cancellations on one
controller. State lives in memory. After a restart, register the history
again and refresh the handle and salt together. Keep normal inference
available during outages. See [production deployment](deployment.md).
