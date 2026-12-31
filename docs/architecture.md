# Architecture and simulator decision

## Worker-local experiments

The [worker-local experiments](serving/worker-local.md) isolated each worker’s cache. Dynamo uses placement metadata. Each worker owns
its vLLM GPU cache and a separate LMCache host cache. Hints can prepare
a known prefix before demand. An alternate worker either reuses its own
copy or computes the missing prefix. The [experimental admission policy](../src/kvcue/serving/adaptive.py)
uses queue observations, outstanding work and recent prefix completions
to limit speculative warm-ups. The [A100 results](serving/private-hardware.md)
support keeping that policy opt-in.

The [final scheduling study](serving/intent-scheduling.md) separated
worker selection from prefetch. The [gateway policy](../src/kvcue/serving/intent.py)
could pick a worker at submission, tentatively select one when a hint
arrived, or also dispatch a one-token warm-up. It rechecked the choice
at submission and used Dynamo to target the selected worker. The Dynamo
control let the router choose independently. Decisions 001–008 below
document the earlier experiments for reproducibility.

## Decision 001 · BLIS for milestone 1

Use [BLIS v0.26.3](https://github.com/inference-sim/inference-sim/tree/v0.26.3)
for offline experiments. BLIS owns the simulation clock, scheduling, KV
allocation and the embedded llm-d router. KVCue owns the trace, choice of
scenario, validation and comparison. Python calls an isolated executable.

The deciding test is whether replaying identical arrivals reproduces each
request’s placement, timing and cache use. The [baseline](simulation/baseline.md) passes
this test on CPU. BLIS also models [shared secondary storage](https://github.com/inference-sim/inference-sim/blob/v0.26.3/cmd/engine_tier_storage.go).
The [shared-cache experiment](simulation/shared-cache.md) tests its storage callbacks
and capacity limits.

[llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim) serves
real-time HTTP and gRPC requests and publishes cache events. Consider it for
gateway integration tests if we need a live endpoint. Running both simulators
now would give us two clocks and two sets of configuration to reconcile.

## Decision 002 · Bound shared storage at the file operation

Variant B builds a separate BLIS binary. A small [patch](../scripts/blis/storage.patch)
for the pinned simulator passes lookups and completed storage jobs to the
Python runner over an inherited socket. Python makes admission and eviction
decisions before BLIS continues. BLIS advances virtual time and handles
fallback, so subsequent scheduling and placement can respond to the transfer.
The patch also charges the shared link for every tensor-parallel shard.
See the [protocol](simulation/shared-cache.md) for the sizing checks and limitations.

## Decision 003 · Multiple clients share selected prefixes across workers

```mermaid
flowchart LR
    A[Client alpha] -->|hint and demand| G[Python gateway]
    B[Client beta] -->|hint and demand| G
    G -->|demand and optional warm-ups| R[Embedded llm-d router]
    G -->|direct mode| P[Python transfer admission]
    P -->|approved read| S
    R --> W0[Worker 0 with local KV]
    R --> W1[Worker 1 with local KV]
    W0 -.->|KV events and load| R
    W1 -.->|KV events and load| R
    W0 <-->|publish and retrieve| S[Bounded shared KV]
    W1 <-->|publish and retrieve| S
    S --> L[Publisher and transfer log]
    G --> H[Hint lifecycle log]
```

The shared store decouples the **client** that produced a prefix from the
client that can use it, and the **worker** that published it from the worker
that serves the next request. The [experiments](simulation/client-hints.md) exercise
these dimensions separately. Two clients can share an approved system prefix.
One client can also move a private prefix away from a busy worker.

The trace supplies trusted synthetic identities and a server-owned allowlist.
The gateway resolves a reference to a prior request, admits limited speculative
work and schedules it before the prompt. The simulator still chooses a worker
for every request. Its [replay interface](https://github.com/inference-sim/inference-sim/blob/v0.26.3/sim/workload/replay.go#L34-L99)
accepts requests and deadlines. The original study uses a one-token warm-up because that
interface exposes no standalone client KV copy. Stable demand IDs preserve
the simulator's [per-request token streams](https://github.com/inference-sim/inference-sim/blob/v0.26.3/sim/workload/streams.go#L84-L89).
No future worker assignment or timing result informs admission.

## Decision 004 · Score workers on the simulator clock

Python selects the [weights](../src/kvcue/adapters/blis_routing.py) and
renders the [endpoint picker](../configs/blis/prefix-routing.yaml.in)
with the scenario's model and block size. The embedded llm-d router scores
eligible workers at each arrival. It updates its local prefix index from
engine KV events. The shared store handles reads after placement. Each
worker still checks which blocks it can actually reuse.

The same policy runs for warm-ups and demand. A worker can gain or lose KV
or become busy in between, so a warm-up never binds a later request. The
[routing study](simulation/routing.md) changes the policy independently of gateway
admission and storage. Its `load-queue` control keeps the prefix index enabled
with zero weight. The original load-only configuration remains the default.

## Decision 005 · Run dedicated reads through the BLIS link simulator

The optional [transfer extension](../scripts/blis/transfer.patch) adds a
cluster event for each dispatch. It derives full block keys from the
authorized source prefix, snapshots the workers and asks Python to choose
a destination. Python checks the [bounded directory](../src/kvcue/cache/shared.py)
and applies the [admission policy](../src/kvcue/gateway/admission.py).

BLIS prices approved reads using the same storage link as demand. At
completion, Python validates the files again. The worker checks capacity
and prefix dependencies, allocates from its native KV block pool and
publishes cache events to the router. Demand arrives independently and
performs its usual lookup. Only actual inference reaches the engine's
request queue in direct mode.

The [transfer study](simulation/transfers.md) compares this path with the original
one-token warm-up and with hints disabled. All four arms can run on the
same extended executable. The two older executables remain unchanged.

## Decision 006 · Decide before shared transfers start

The [I/O study](simulation/policies.md) uses a separate `.tools/blis-policy` binary.
The [additional patch](../scripts/blis/policy.patch) supplies two
callbacks on the existing private socket. Python makes the decisions.

1. **Write.** Before BLIS pins host chunks and registers a filesystem
   transfer, the directory checks the proposed keys. The filtered path
   submits only missing blocks. It retains key order. A fully redundant
   job takes no link time. A partial write can still race another writer.
   The lookup leaves LRU order unchanged.
2. **Read at demand.** Local and host hits keep their usual path. At
   the first resolved shared hit that would start a new promotion, BLIS
   prices the shared and host copies and reports current competition on
   each link. A refusal returns a miss to the scheduler so normal prefill
   can proceed. The decision holds through retries. The estimate can
   differ from the final payload as further lookups resolve.

For **advance reads**, Python charges a single token bucket across both
workers after availability, duplicate and concurrency checks. The bucket
is independent of the BLIS link model. The link still handles contention
for every dispatched copy, including expired transfers. The rate cap
does not throttle demand reads or writes. All three mechanisms apply
only when the study explicitly supplies an I/O policy.

The optional [projected policy](simulation/policies.md#final-demand-decision)
uses a private copy of BLIS link state to price the new read and staging
step. BLIS also reports outstanding prompt tokens from other requests.
Python credits possible overlap up to the estimated cost of one candidate
prefix. The original modes and their default study remain reproducible.

## Decision 007 · Separate CPU validation from serving

The [CPU validation](serving/cpu-transport.md) spawns two isolated workers in sequence.
They exchange serialized prefix KV through a local temporary directory.
The receiver compares restored inference with full prefill from the same
token IDs. Optional packages live in a separate environment so the BLIS
runner stays independent of PyTorch and model downloads.

## Decision 008 · Test the value of hints with fixed serving infrastructure

The [live experiment](serving/shared-hardware.md) puts hint admission in KVCue, demand
routing in NVIDIA Dynamo, inference in vLLM and tiered storage in LMCache.
A completed host prefetch, a router match and an actual reduction in
prompt computation are three separate observations. The driver fixes the
target of advance reads, holds routing constant across arms and uses the
same shared storage and budgets for the two predictors. Recreating the
container between arms isolates cache state. The [launcher](serving/deployment.md)
requires dedicated hardware. The test servers exercise HTTP contracts
without providing hardware measurements.

Three smaller experiments isolate failure modes before GPU deployment.
[Mocker](serving/mocker.md) exercises the live frontend and router with independent
simulated worker caches. [CPU validation](serving/cpu-cache.md) uses two successive
vLLM engines and separate LMCache servers. A temporary shared filesystem
is the only path between them. [DynoSim](serving/dynosim.md) replays the workload
offline across accelerator models and replica counts. Both routing studies
use local KV only. The physical experiment adds a shared L2 and asks whether
advance reads help when workers can retrieve on demand.

## How to change the system

```text
src/kvcue/
  cli.py                 Select the backend and parse arguments
  report.py              Validate and display saved runs without a simulator
  contracts.py           Request, Hint, Trace, Result, Measurement, Backend
  gateway/
    signals.py           Client-scoped admission, cancellation and replay
    admission.py         Choose a direct target and decide whether to read
    io_policy.py         Budget speculative bytes and price demand reads
    observations.py      Reconcile preparation, demand and worker backlog
  experiments/
    workload.py          Generate or reload a versioned trace
    runner.py            Execute, validate and save a run
    metrics.py           Aggregate comparable outcomes
    reporting.py         Render terminal and Markdown reports and comparisons
    capacity.py          Pair local and shared policies on one trace per seed
    capacity_report.py   Validate replays and summarize capacity effects
    prefix_workload.py   Vary client histories and generate server predictions
    prefix_study.py      Configure length sweeps and calibrate prefill estimates
    prefix_report.py     Verify matched inputs and compare all six policies
    policy_study.py      Pair write, prediction and demand controls
    policy_audit.py      Reconcile decisions with transfer and request logs
    policy_report.py     Compare traffic, latency and demand choices
    local_load.py        Matched background pressure on two workers
    load_report.py       Validate and summarize the load sweep
    paired.py            Measure linked reuse and plot per-seed latency changes
  adapters/
    blis.py              Translate trace formats and invoke the binary
    blis_routing.py      Select worker scoring rules and verify decision logs
    blis_storage.py      Apply the B configuration and handle storage callbacks
    blis_transfer.py     Connect hint events, storage lookups and direct reads
    blis_policy.py       Check write membership and answer demand probes
  cache/
    shared.py            In-memory KV directory and bounded LRU storage
  validation/
    transport.py         Versioned frame and expected prefix identity
    cpu.py               KV extraction, restoration and output comparison
    benchmark.py         Worker roles and timing boundaries
  serving/
    adaptive.py          Admission under worker pressure
    intent.py            Scheduling with optional hints and one-token warming
    plan.py              Matched demand, pressure and hint schedules
    mocker.py            Live routing and local reuse observations
    cpu_cache.py         CPU publication, retrieval and isolation checks
    dynosim.py           Trace conversion and paired scaling comparisons
    probes.py            Placement, cache transfer and isolation checks
    dynamo.py            Streaming completions and route metadata
    lmcache.py           Asynchronous MP host prefetch and polling
    run.py               Independent demand, pressure and prefetch pools
    metrics.py           Per-worker engine and cache metrics
    report.py            Evidence checks and matched comparisons
configs/serving/         Paired GPU workload settings
scripts/serving/         CPU, simulation and GPU launchers and offline checks
configs/blis/            Versioned scenario and routing configuration
configs/diagnostics/     Sensitivity controls for the pinned simulator
configs/traces/          Small controlled experiments
scripts/                 Tool setup, simulator patches, studies and diagnostics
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
