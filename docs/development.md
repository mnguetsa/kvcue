# Development

Use Python 3.11 or newer, Git, Make and [uv](https://docs.astral.sh/uv/).
From a fresh checkout, start with the local demo and the test suite.

```sh
git clone https://github.com/mnguetsa/kvcue.git
cd kvcue
make demo
make check
make smoke
```

The first run downloads the locked dependencies. The tests use fixtures,
temporary local ZeroMQ sockets and a loopback worker. No GPU or model
download is needed. The [automatic detection guide](automatic-residency.md)
also includes a live vLLM check.

## Find the relevant code

| Directory | Contents |
| --- | --- |
| [src/kvcue](https://github.com/mnguetsa/kvcue/tree/main/src/kvcue) | Admission logic, CLI, vLLM adapter, HTTP service, metrics and default settings |
| [tests](https://github.com/mnguetsa/kvcue/tree/main/tests) | Unit and service tests |
| [examples](https://github.com/mnguetsa/kvcue/tree/main/examples) | [Multi-turn chat](recipes.md#multi-turn-chat-with-vllm), verification probes and a deployment manifest |
| [benchmarks](https://github.com/mnguetsa/kvcue/tree/main/benchmarks) | Trace replay, fixtures and published measurements |
| [docs](https://github.com/mnguetsa/kvcue/tree/main/docs) | Markdown pages and site assets |

## Check a change

- `make check` checks formatting and lint with Ruff, then runs pytest.
- `make smoke` starts the service and a test worker on loopback and exercises the installed package.
- The [live system suite](verification.md#full-system-test) tests an installed wheel with two dedicated vLLM workers and a Chromium client. It deliberately fills the staging caches.
- `make build` creates a wheel and source distribution in `dist/`. Benchmarks and model dependencies stay outside the package.
- `make trace` downloads trace data and runs the [benchmark study](benchmarking.md). It is separate from the offline tests.

Add a regression test for behavior changes. For admission changes, include
both a warm-up case and a case that skips work. Preserve tenant boundaries
and compare policies under the same demand schedule. Report simulations
and hardware measurements separately.

## Preview the documentation

```sh
make docs
make docs-serve
```

Open [the local preview](http://127.0.0.1:8080/) and stop it with Ctrl+C.
The Makefile runs Zensical in an isolated tool environment. Edit `docs/`,
add new pages to `zensical.toml`, and use relative `.md` links between guides.
The [documentation workflow](https://github.com/mnguetsa/kvcue/actions/workflows/docs.yml)
checks changes on pull requests and publishes the generated `site/` directory
to GitHub Pages from `main`.

## Submit a change

Read the [contribution guide](https://github.com/mnguetsa/kvcue/blob/main/.github/CONTRIBUTING.md)
for the fork and pull request workflow. Include what changed, how to
reproduce it and which checks you ran.
Use synthetic examples in issues and pull requests. Keep raw traces, real
prompts, credentials, worker addresses and generated runs out of Git.

Follow the [security policy](https://github.com/mnguetsa/kvcue/security/policy)
to report suspected vulnerabilities privately. KVCue uses the
[Apache License 2.0](https://github.com/mnguetsa/kvcue/blob/main/LICENSE).
