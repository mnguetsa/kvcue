<h1 align="center">
  <img src="docs/assets/kvcue.svg" alt="" width="40" height="40" align="top">
  KVCue
</h1>

<p align="center">
  <strong>Selective KV Cache Prefetching for Long-Context LLM Conversations</strong>
</p>

<p align="center">
  <a href="https://github.com/mnguetsa/kvcue/actions/workflows/test.yml"><img src="https://github.com/mnguetsa/kvcue/actions/workflows/test.yml/badge.svg?branch=main" alt="Test and package on main"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.2.0rc2-6f42c1" alt="Version 0.2.0rc2"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11 or newer"></a>
  <a href="https://mnguetsa.github.io/kvcue/configuration/"><img src="https://img.shields.io/badge/default-shadow%20mode-0f766e" alt="Shadow mode by default"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="https://mnguetsa.github.io/kvcue/">Documentation</a> ·
  <a href="#results">Results</a> ·
  <a href="https://mnguetsa.github.io/kvcue/deployment/">Deployment</a> ·
  <a href="https://mnguetsa.github.io/kvcue/faq/">FAQ</a>
</p>

<p align="center">
  ⭐ If you find KVCue useful, <a href="https://github.com/mnguetsa/kvcue">give it a star on GitHub</a>.
</p>

KVCue uses the time someone spends typing to prepare a long conversation’s
key-value (KV) cache on a vLLM worker. The draft stays on the client.
Use KVCue as a Python SDK or a private HTTP service.

## How it works

Your **app backend** registers the chat history with KVCue and saves the
handle it gets back. When you start typing, the backend sends just the
handle and a `typing` event.

```json
{"handle": "<returned-handle>", "event": "typing"}
```

The [default heuristic](https://mnguetsa.github.io/kvcue/automatic-residency/#default-heuristic)
needs no event socket. It treats eviction as likely after at least 60
seconds and enough new prompt processing to fill the worker’s GPU cache
once. Smart mode prepares a long history only if the worker is idle and
there’s enough time.

[Optional vLLM KV events](https://mnguetsa.github.io/kvcue/automatic-residency/#enable-kv-events)
let KVCue estimate how much history each worker still holds and recommend
the idle worker with the longest match.

When you press **Send**, the backend forwards your message immediately.
It can use KVCue’s worker recommendation if one is ready.

<p align="center">
  <a href="https://mnguetsa.github.io/kvcue/architecture/"><img src="docs/assets/architecture.svg" width="540" alt="KVCue warms worker A for this chat. The router sends the follow-up to A and other chats to worker B."></a>
</p>

One controller supports [multiple vLLM workers](https://mnguetsa.github.io/kvcue/multi-worker/) and warms at most one per hint.
[NVIDIA Dynamo and LMCache](https://mnguetsa.github.io/kvcue/architecture/) are optional for routing and KV storage.

## Quickstart

### Try the offline demo

With Python 3.11+ and Git, install KVCue and try it without a GPU or model.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "kvcue[server] @ git+https://github.com/mnguetsa/kvcue.git@main"
kvcue demo
kvcue demo --mode shadow
```

The demo uses a simulated worker. Smart mode reuses **7,680 synthetic
tokens**. Shadow mode records `would_warm` without preparing the cache.

### Use KVCue with vLLM

1. [Install KVCue on your server](https://mnguetsa.github.io/kvcue/installation/#install-from-github). Skip this step if you ran the demo in the same Python environment.
2. Run `kvcue init` to create `kvcue.toml`, then [connect a vLLM worker](https://mnguetsa.github.io/kvcue/quickstart/#2-connect-one-worker) with prefix caching enabled.
3. [Start KVCue in shadow mode](https://mnguetsa.github.io/kvcue/quickstart/#3-start-the-service-in-shadow-mode) and [send your first hint](https://mnguetsa.github.io/kvcue/quickstart/#4-register-a-history-and-send-a-hint).
4. [Connect your app backend](https://mnguetsa.github.io/kvcue/recipes/#connect-the-gateway) and follow the [production deployment guide](https://mnguetsa.github.io/kvcue/deployment/).

> [!IMPORTANT]
> **The event socket helps KVCue avoid spending GPU time on chat history that’s already cached.**
> We recommend [enabling KV events](https://mnguetsa.github.io/kvcue/quickstart/#option-b-kv-events) when KVCue and vLLM can share a private socket on the same host.

## Results

### Streaming tests on 2x NVIDIA A100 GPUs

Each vLLM version ran Qwen3-0.6B on its own 40 GB GPU. We measured the
average wait from **Send to first visible text** across 100 matched
trials per length and version. A typing hint gave an idle worker one
second to prepare a fully evicted history. A second request started at Send.

**Smart mode defaults to 4,096 tokens** for both history length and
missing tokens. It skipped the 2,048-token histories. For that length,
we also tested [lower thresholds](https://mnguetsa.github.io/kvcue/benchmarking/#average-wait-after-send)
to allow prefetching.

**Reduction** compares no hint with tuned smart at 2,048 tokens and
default smart at 4,096 and 7,680 tokens.

| Tokens | vLLM | No hint | Default smart | Tuned smart | Reduction |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,048 | 0.35 | 127.0 ms | 125.5 ms | 104.6 ms | **17.6%** |
| 2,048 | 0.36 | 60.4 ms | 59.7 ms | 50.7 ms | **16.0%** |
| 4,096 | 0.35 | 148.0 ms | 103.3 ms | — | **30.2%** |
| 4,096 | 0.36 | 89.9 ms | 52.5 ms | — | **41.7%** |
| 7,680 | 0.35 | 156.2 ms | 101.5 ms | — | **35.0%** |
| 7,680 | 0.36 | 126.5 ms | 51.5 ms | — | **59.3%** |

A dash means we skipped a separate tuned run because both settings
already admitted the full history. Each test used vLLM KV events on a
fixed worker. Compare within each row because 0.35 ran in eager mode
and 0.36 used compiled execution.

[Measurements, confidence intervals and reproduction steps](https://mnguetsa.github.io/kvcue/benchmarking/#a100-streaming-tests)

### Earlier long-history experiments

These experiments measured time to first token on follow-ups sharing at
least 7,680 tokens with the previous turn.

| Long-history workload | Mean wait without hints | With hints | Reduction |
| --- | ---: | ---: | ---: |
| Qwen replay, 1,419 follow-ups | 349.90 ms | 311.82 ms | **11.0%** |
| Qwen replay, fully evicted subset | 539.10 ms | 428.00 ms | **21.0%** |
| 2x NVIDIA A100 GPUs, fully evicted, six paired tests | 190.81 ms | 75.35 ms | **60.5%** |

The simulation retained background traffic. The GPU tests pinned workers
and prepared the prefix before submission. These results predate the
heuristic and automatic worker selection. [Methods, p95 and limitations](https://mnguetsa.github.io/kvcue/benchmarking/).

## Documentation

- [Installation](https://mnguetsa.github.io/kvcue/installation/) and [Quickstart](https://mnguetsa.github.io/kvcue/quickstart/)
- [Multi-turn vLLM example](https://mnguetsa.github.io/kvcue/recipes/#multi-turn-chat-with-vllm) and [frontend integration](https://mnguetsa.github.io/kvcue/recipes/#frontend-integration)
- [Configuration](https://mnguetsa.github.io/kvcue/configuration/) and [CLI reference](https://mnguetsa.github.io/kvcue/cli/)
- [Python SDK](https://mnguetsa.github.io/kvcue/sdk/) and [HTTP API](https://mnguetsa.github.io/kvcue/api/)
- [Benchmarking guide](https://mnguetsa.github.io/kvcue/benchmarking/)
- [FAQ](https://mnguetsa.github.io/kvcue/faq/) · [简体中文](https://mnguetsa.github.io/kvcue/faq-zh/)

## Deployment

Follow the [production deployment guide](https://mnguetsa.github.io/kvcue/deployment/) for Docker,
Kubernetes and rollout checks. See [logs and metrics](https://mnguetsa.github.io/kvcue/monitoring/)
for Prometheus and Grafana.

## Community

[Contributing](.github/CONTRIBUTING.md) · [Get help](https://github.com/mnguetsa/kvcue/issues) · [Report a vulnerability](.github/SECURITY.md) · [Apache 2.0 license](LICENSE)
