# Architecture and simulator decision

## Decision 001 · BLIS for milestone 1

Use [BLIS v0.26.3](https://github.com/inference-sim/inference-sim/tree/v0.26.3)
for offline experiments. BLIS owns the simulation clock, scheduling, KV
allocation and the embedded llm-d router. KVCue owns the trace, choice of
scenario, validation and comparison. Python calls an isolated executable.

The deciding test is whether replaying identical arrivals reproduces each
request’s placement, timing and cache use. The [baseline](baseline.md) passes
this test on CPU. BLIS also models [shared secondary storage](https://github.com/inference-sim/inference-sim/blob/v0.26.3/cmd/engine_tier_storage.go).
The [shared-cache experiment](shared-cache.md) tests its storage callbacks
and capacity limits.

[llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim) serves
real-time HTTP and gRPC requests and publishes cache events. Consider it for
gateway integration tests if we need a live endpoint. Running both simulators
now would give us two clocks and two sets of configuration to reconcile.

**Open question for milestone 3.** Can we submit a hint at a specific time
before demand, choose a destination, observe readiness, and cancel it?
BLIS exposes [scheduler prefetch depth](https://github.com/inference-sim/inference-sim/blob/v0.26.3/substrate/contracts/spec/deployment/deployment.go).
That setting alone cannot establish that the client caused a transfer.
Verify this seam before comparing hint policies.

## Decision 002 · Bound shared storage at the file operation

Variant B builds a separate BLIS binary. A small [patch](../scripts/blis/storage.patch)
for the pinned simulator passes lookups and completed storage jobs to the
Python runner over an inherited socket. Python makes admission and eviction
decisions before BLIS continues. BLIS advances virtual time and handles
fallback, so subsequent scheduling and placement can respond to the transfer.
The patch also charges the shared link for every tensor-parallel shard.
See the [protocol](shared-cache.md) for the sizing checks and limitations.

## How to change the system

```text
src/kvcue/
  cli.py                 Select the backend and parse arguments
  report.py              Validate and display saved runs without a simulator
  contracts.py           Request, Trace, Result, Measurement, Backend
  experiments/
    workload.py          Generate or reload a versioned trace
    runner.py            Execute, validate and save a run
    metrics.py           Aggregate comparable outcomes
    reporting.py         Render terminal and Markdown reports and comparisons
  adapters/
    blis.py              Translate trace formats and invoke the binary
    blis_storage.py      Apply the B configuration and handle storage callbacks
  cache/
    shared.py            In-memory KV directory and bounded LRU storage
configs/blis/            Versioned scenario and routing configuration
configs/diagnostics/     Sensitivity controls for the pinned simulator
configs/traces/          Small controlled experiments
scripts/                 Tool setup and repeatable TTFT investigation
tests/unit/              Workload, validation, metrics and translation
tests/integration/       Real executable, replay and capacity checks
```

To add a backend, implement `Backend.run(trace, directory)` in a new adapter.
Return one result per input with its original index and arrival time. Record
unsuccessful outcomes and leave unavailable timings empty. Save native files
inside the supplied directory. Wire the adapter into `cli.py` and add a replay
test. [FixedLatency](../tests/unit/test_experiments.py) is a minimal test double.

To retire a tool, remove its CLI wiring, adapter, config, setup and integration
tests. Keep trace generation and metrics independent of external packages.
A change in measurement semantics needs a new protocol version.

## Planned extensions

| Milestone | Where the change belongs | What to verify |
| --- | --- | --- |
| 3 · Client signal | Add Python `gateway/` and extend the trace schema for hint events | Timing, expiry, cancellation and safe demand fallback |
| 4 · Routing | Add policy configs or Python `policies/` for custom decisions | Separate locality from queue pressure and prefetch effects |
| 5 · Experiments | Extend `experiments/` with sweeps and analysis | Matched traces, resource budgets and uncertainty |
| 6 · Tensor validation | Add a separate CPU validation adapter and optional dependencies | Restored model output matches the reference within tolerance |
| 7 · Serving | Add a live serving adapter, with vLLM and LMCache as candidates | Distinguish observed wall time from simulated time |
