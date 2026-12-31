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

With Python 3.11+ and Git, try the in-memory demo without a GPU or model.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "kvcue[server] @ git+https://github.com/mnguetsa/kvcue.git@main"
kvcue demo
kvcue demo --mode shadow
kvcue init
```

The smart demo reuses **7,680 synthetic tokens**. Shadow mode records
`would_warm` and prepares none. `kvcue init` creates `kvcue.toml` in shadow
mode. [Connect a vLLM worker](https://mnguetsa.github.io/kvcue/quickstart/)
and [tune the defaults](https://mnguetsa.github.io/kvcue/configuration/#automatic-cache-estimates)
before switching to smart mode.

## Results

### A100 streaming tests

We ran **100 paired trials per vLLM version** on NVIDIA A100 GPUs. Each
pair used the same fully evicted 7,680-token history, once without a hint
and once with a typing hint one second before Send. A second request
streamed alongside each follow-up.

The table shows the average wait from Send to the first visible text.

| vLLM | Without hints | With KVCue | Improvement |
| --- | ---: | ---: | ---: |
| 0.35 | 170.9 ms | 104.5 ms | **38.9%** |
| 0.36 | 132.8 ms | 55.0 ms | **58.6%** |

Smart mode used vLLM KV event sockets on a fixed worker for all 200 hints.
Compare each row with its own baseline. vLLM 0.35 ran in eager mode and
0.36 used compiled execution.
[Measurements and confidence intervals](https://mnguetsa.github.io/kvcue/benchmarking/#a100-streaming-tests)

### Earlier long-history experiments

These experiments measured time to first token on follow-ups sharing at
least 7,680 tokens with the previous turn.

| Long-history workload | Mean wait without hints | With hints | Reduction |
| --- | ---: | ---: | ---: |
| Qwen replay, 1,419 follow-ups | 349.90 ms | 311.82 ms | **11.0%** |
| Qwen replay, fully evicted subset | 539.10 ms | 428.00 ms | **21.0%** |
| Idle A100s, fully evicted, six paired tests | 190.81 ms | 75.35 ms | **60.5%** |

The simulation retained background traffic. The A100 tests pinned workers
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
