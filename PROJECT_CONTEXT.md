# KVCue research plan

**Last updated** 2026-12-30

KVCue is an independent systems research project. The first milestone is a GPU-free simulation.

This document describes research objectives, constraints, and proposed experiments. Variants [A](docs/baseline.md), [B](docs/shared-cache.md), [C and B with client hints](docs/client-hints.md), [D1 and routing controls](docs/routing.md) and [D2–D3](docs/transfers.md) run on CPU with BLIS. The first [shared capacity sweep](docs/capacity.md) compares them under matched demand. The simulator study is frozen. [CPU validation](docs/hardware.md) measured real KV transport. GPU serving remains untested.

## 1. Research question and objectives

### Confirmed research question

> Under what workload and resource conditions does client-driven KV cache prefetching improve on cache-aware routing alone, and how can the serving system identify those conditions before it starts a transfer?

Assess p95 and p99 time to first token, redundant prefill and resource use under constrained memory and bandwidth. Compare with both local and shared routing without hints. The latter isolates the incremental effect of advance reads. Include a history-only server predictor to test the value of client information.

### Primary objectives

**Two reasons for shared storage.** Multiple independent clients send early hints. One client can reuse an explicitly shareable prefix computed for another client. Separately, an overloaded worker may already hold a client's prefix while a less busy worker could serve the request sooner. Shared KV lets that second worker retrieve the prefix before demand. Evaluate both cases, including simultaneous hints, while isolating private conversation history.

1. Investigate whether a client can signal an upcoming inference request sufficiently early to prefetch valid KV cache blocks.
2. Enable reuse of previously computed KV state across independent inference workers through a shared external cache.
3. Route each request to a worker using cache locality, availability, queue pressure and resource constraints rather than load balancing alone.
4. Quantify reductions in p95/p99 time to first token (TTFT), redundant prefill work and cache-related blocking.
5. Characterize trade-offs: network traffic, speculative/wasted prefetch, storage capacity, GPU/worker memory pressure, eviction, interference with ongoing requests, and routing imbalance.
6. Determine when retrieval, retention, or recomputation is preferable.

### Secondary objective: inference cost

Assess whether the design can reduce total serving cost, not just latency. Avoided prefill work can increase throughput and potentially reduce the number of GPU resources needed at a fixed service-level objective (SLO). External memory, network traffic, orchestration, and wasted speculation are costs too.

Serving cost is a secondary outcome. The primary question concerns tail latency and redundant computation.

Success is a defensible, reproducible comparison, including cases where the approach loses. A negative result or a well-characterized crossover point is valuable. Do not claim a positive speedup or cost reduction before measuring it.

## 2. Motivation and research background

A standard causal transformer computes learned query, key and value projections per layer:

```text
Q = X W_Q
K = X W_K
V = X W_V
Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k) + M) V
```

Here, M is the causal mask when applicable. During prefill the model processes the input sequence; during ordinary autoregressive decoding, it calculates the new token's Q, K, V at each layer and attends against the existing K/V tensors plus the new K/V. Earlier causal hidden states do not change when a suffix is appended, so their K/V can be reused. Queries from earlier tokens are not generally needed in later decoding.

A KV cache is model-specific activation state, not model weights or a response cache. Reuse requires an exact compatible token prefix and execution context. Prefix state depends on all earlier tokens and their positions; identical suffix text does not imply reusable KV state.

For dense attention with sequence length n and head dimension d, the attention arithmetic for a full prefill is O(n²d) per head, and a single cached decode step is O(nd). These are attention-only complexities, not end-to-end inference latency models. FlashAttention can reduce memory IO without eliminating quadratic dense-prefill arithmetic. Prefix reuse skips recomputing cached prefix states but new tokens still attend to the prefix. A fully cached prompt may require a final-token computation or other engine-specific handling to obtain next-token logits.

Approximate raw KV cache bytes for a conventional dense transformer:

```text
KV_bytes = 2 * layers * kv_heads * head_dim * tokens * sequences * bytes_per_element
```

Factors: K and V, all attention layers, number of KV heads (not necessarily query heads), context length, concurrent sequences, dtype. Excludes model weights, activations, allocator metadata, fragmentation, compression metadata and sharing. For mixed layer architectures or uneven dimensions, sum per layer. GQA and MQA share KV heads and reduce storage/transfer relative to MHA.

Illustrative example: 32 layers, 8 KV heads, head dimension 128, BF16 (2 bytes) = 128 KiB/token. A 20,000-token prefix is about 2.44 GiB of raw KV state. This is hypothetical, not a measured Qwen configuration.

The central systems question is when external transfer is preferable to recomputation:

```text
T_fetch ≈ lookup + queue + serialization + bytes/effective_bandwidth
          + deserialization + destination installation
visible_fetch_wait ≈ max(0, T_fetch - usable_prefetch_lead_time)
```

The timeline approximation assumes overlap is possible; actual contention and installation may alter both quantities. A local hit, remote fetch, or recompute can each be optimal depending on queue depth, cache state, bandwidth, available memory, and request timing.

## 3. Confirmed constraints and project status

- **The initial prototype must run without a GPU.**
- GPU validation is optional and requires approved resources and a budget.
- Focus on constrained worker memory, network bandwidth/latency, shared-cache capacity and realistic contention, rather than assuming unbounded infrastructure.
- Use synthetic workloads or approved public data.
- The gateway and control plane will use Python. Section 7 distinguishes this decision from the tools still under evaluation.

## 4. Architecture (proposed)

### Logical architecture

```mermaid
flowchart LR
    Client["Client A / workload driver"]
    Other["Client B and other concurrent clients"]
    Gateway["Python gateway / orchestrator"]
    Directory["Cache directory + worker state"]
    Store["Shared external KV storage"]
    W1["Worker A: local KV + scheduler"]
    W2["Worker B: local KV + scheduler"]
    W3["Worker N: local KV + scheduler"]
    Obs["Metrics / traces / benchmark results"]

    Client -->|Early prefetch hint| Gateway
    Client -->|Final inference request| Gateway
    Other -->|Independent hints and requests| Gateway
    Gateway <-->|Lookup / updates| Directory
    Gateway -->|Prefetch / inference| W1
    Gateway -->|Prefetch / inference| W2
    Gateway -->|Prefetch / inference| W3
    W1 <-->|KV block transfer| Store
    W2 <-->|KV block transfer| Store
    W3 <-->|KV block transfer| Store
    W1 -. capacity / locality .-> Directory
    W2 -. capacity / locality .-> Directory
    W3 -. capacity / locality .-> Directory
    Gateway -.-> Obs
    Store -.-> Obs
    W1 -.-> Obs
    W2 -.-> Obs
    W3 -.-> Obs
```

Separate the control plane (client hints, routing, directory, reservations, telemetry) from the data plane (KV tensors/blocks). The client must not upload arbitrary KV tensors or choose unauthorized cache entries. The gateway should generally coordinate transfers rather than proxy bulk tensor bytes itself.

### Components and responsibilities

| Component | Responsibilities |
| --- | --- |
| Clients / workload generator | Track client-scoped events and authorized prefix references. Simulate concurrent hints, common system prompts, private histories, think time, demand and abandonment |
| Gateway / orchestrator | Expose inference and prefetch APIs; validate hints; choose worker; manage hint lifecycle, reservations, timeouts, admission, deduplication, fallback and observability |
| Cache directory | Track compatible block IDs, available locations, size, state, generation/version, expiry and worker health/queue/memory summaries; advisory metadata, not proof data is present |
| Shared external cache | Capacity-bounded storage of immutable compatible KV blocks with get/put, expiry/eviction and integrity checks; allow workers to reuse cache regardless of which worker computed it |
| Inference worker | Process requests; manage local cache and bounded allocations; publish state; install valid prefetched blocks; recompute misses; model prefill/decode/queue and transfer costs in simulation |
| Benchmark and observability | Generate controlled reproducible workloads; record request/phase timings, cache/routing decisions, resource usage and cost estimates |

### Execution modes

1. **GPU-free simulation (initial):** simulated inference workers and realistic resource constraints. Use simulator-based timings; no claim that simulated results are observed GPU speedups.
2. **CPU functional validation:** real small-model KV tensor extraction, serialization, transfer, restore, resumed inference and comparison with uncached generation. Tests the correctness seam; it cannot establish GPU throughput.
3. **Optional GPU validation:** real vLLM workers and a compatible external KV connector, with the same metrics and experimental variants; calibrate simulation parameters and challenge earlier conclusions.

## 5. Detailed request and prefetch lifecycle (proposed)

### Prior inference request

1. Client submits an ordinary inference request for a conversation.
2. Gateway routes it to a healthy worker.
3. Worker computes missing KV blocks; eligible completed immutable blocks become available to the shared store according to an explicit write policy.
4. Cache directory records verified available locations and metadata (or worker publishes an event). A failed store write must not advertise availability.
5. Worker returns generated tokens; client and server retain sufficient authorized prefix/session identity for a later request.

### Client-driven prefetch

1. Client begins a subsequent turn, e.g. typing a message or emitting another application-specific intent signal, before it submits the final prompt.
2. Client sends a best-effort hint referencing already-known prefix state. It need not expose unfinished text. A hint does not prove a future request will happen or that the final prompt is unchanged.
3. Gateway validates session/scope, request age and quota; resolves compatible prefix and candidate workers/locations.
4. Choose whether to prefetch at all. If admitted, select a worker, reserve bounded capacity and schedule missing blocks from shared storage.
5. Deduplicate equivalent in-flight work; prioritize demanded work and foreground traffic over speculation.
6. Track prefetch lifecycle and readiness. Cache blocks may be evicted during lead time; revalidate on use.
7. Hint expires/cancels if client abandons the request, changes prefix, waits too long, or capacity becomes constrained. Reclaim reservations and cancel not-yet-started transfers where feasible.

### Final inference request

1. Client submits the actual prompt and an optional hint ID.
2. Gateway independently verifies the actual compatible token prefix; a hint never substitutes for validating the final request.
3. Route considering readiness, current queue, capacity, worker health and transfer/recompute estimates. Prefetch assignment is a soft preference, not an unconditional sticky route.
4. Reuse valid local blocks; fetch remaining blocks if estimated useful; recompute missing/unavailable/mismatched blocks where necessary.
5. Execute prefill for uncached suffix and decode. If a valid hint is late, allow demand to join an in-flight fetch only within deadline and fallback policy.
6. Record useful/wasted speculative work, routing outcome, visible wait, prefill savings, completion/error, and end-to-end latency.
7. Release request pins and reservations safely. Cache may retain reusable blocks subject to eviction.

Prefetch may be remote-to-worker or, depending on selected backend, remote-to-host-tier then GPU installation. Record precisely which tier is prefetched; a host-cache hit is not equivalent to a GPU-resident hit.

## 6. API and data contracts

The [Python simulation gateway](src/kvcue/gateway/signals.py) accepts timed prefetch, cancellation and demand events in process. [Version 2 traces](docs/client-hints.md) identify clients and explicitly shared prefix groups. Live HTTP endpoints and authenticated sessions remain proposed.

The proposed gateway has two endpoints.

- `POST /v1/cache/prefetch` — advisory, lightweight, asynchronous; normal inference must not depend on it.
- `POST /v1/chat/completions` — OpenAI-compatible serving route / simulation adapter; include prefetch correlation through a documented extension or header that is stripped before forwarding to engines that do not support it.

Illustrative prefetch request body (schema not fixed):

```json
{
  "session_id": "session-123",
  "prefix_id": "server-issued-opaque-prefix-reference",
  "client_event_id": "event-001",
  "expected_model": "experiment-model-id",
  "lead_time_ms": 1000
}
```

Illustrative asynchronous response (HTTP 202 when work is accepted):

```json
{
  "hint_id": "hint-001",
  "status": "accepted",
  "expires_at": "2027-01-01T00:00:00Z"
}
```

Use authentication/session ownership, bounded payloads and idempotent client event IDs. A rejected prefetch or missing/expired hint must not reject an otherwise valid inference request. An internal status/cancellation contract can be added if needed (e.g. accepted, queued, in_flight, ready, consumed, expired, cancelled, failed, rejected). Define worker/cache adapter interfaces before committing to a wire protocol.

Cache metadata should support:

- Namespace/cache scope (tenant or explicitly authorized shared scope).
- Immutable model revision, tokenizer/chat-template identity, adapter identity and relevant execution configuration (dtype/quantization, positional semantics, layout and parallelism compatibility).
- Chain-derived exact token-prefix or block identity, logical position, token span, byte length, checksum, state and version.
- Location(s), expiry, active pins/reference count or equivalent safe ownership mechanism, and cache readiness.
- Worker state: health, queue depth, estimated wait, local free bytes, resident blocks and generation, reservations.
- Hint state: authenticated session, expected prefix, target worker, expiry/deadline, lifecycle state, estimated/actual bytes, timestamps and consumption/cancellation.

Suggested keys use a versioned hash of namespace, model/execution compatibility and the exact preceding token-prefix plus block tokens/position; verify collisions or corruption rather than trusting a client-supplied key. Prefer immutable content-addressed blocks. Do not hash only the block's local tokens without prefix context. Validate compatibility with the actual inference engine's cache-key semantics.

## 7. Technical decisions and alternatives

| Topic | Technology or approach | Status |
| --- | --- | --- |
| Gateway and control plane | Python | The simulated gateway shares data models and test fixtures with the simulator adapter and workload tools. |
| Simulator | BLIS v0.26.3 | Pinned release for local experiments and a separate build with storage callbacks for shared experiments. See the [decision and alternatives](docs/architecture.md). |
| Worker selection | Embedded llm-d router | Python selects a [policy](docs/routing.md). The simulator scores workers using current load, sampled queue depth and local block events. |
| Worker model | BLIS vLLM model with local KV blocks | B adds host staging and a Python directory for one bounded shared filesystem. Client hints use either one-token warm-ups or dedicated reads into the worker pool. |
| CPU functional model | Qwen3-0.6B using Python, PyTorch and Transformers | Verified FP32 prefix transport across processes at 128 and 512 tokens |
| Live worker selection | NVIDIA Dynamo 1.8.0 KV router | [GPU study](docs/serving.md) launcher implemented, live verification pending |
| Real serving engine | vLLM 0.35.0 with Dynamo's completions endpoint | HTTP contract tested with fixtures |
| GPU model | Qwen3-0.6B BF16 for the first two-worker run | Same revision as CPU validation. Qwen3-4B-Instruct-2507 remains a larger candidate |
| Optional GPU environment | NVIDIA L4 with 24 GB, BF16, and an 8,192-token context | Verify compatibility and capacity |
| External KV implementation | LMCache MP 0.5.8 | Separate host pools and one shared RAM-backed filesystem. Verify installed connector, publication, warm-up and actual reuse on hardware |
| Metadata | In-memory directory first; Redis later if multi-process/distributed persistence is required | Proposed separation from tensor storage |
| Local orchestration | Docker Compose with Linux network shaping using `tc netem` where available | Optional for multi-process tests |
| Optional cloud deployment | GKE, Terraform, Helm, Kong | Evaluate if deployment requires them |
| Load generation | Python scenarios and/or k6; vLLM benchmark tools if real serving becomes available | Proposed |
| Observability | Prometheus, Grafana, OpenTelemetry; raw experiment output for analysis | Proposed |
| Exact storage transport | In-process bounded simulation first, then explicit local/LAN transport; actual store to be evaluated | Open decision |

Do not assume Redis is the preferred bulk-tensor store just because it is a directory candidate. Do not integrate both LMCache and Mooncake initially; choose one if and when real integration is needed. Confirm supported connector features against the actual installed versions before coding or making novelty claims.

## 8. Routing, prefetching and memory policies

### Baseline routing and cache-aware routing

**Implemented in simulation.** The baseline balances active requests through the embedded llm-d router. The [milestone 4 policy](docs/routing.md) weights active requests, sampled queue depth and local prefix coverage at 3, 1 and 2. BLIS delivers KV block events to the router. Warm-ups and demand are scored independently. The [gateway](docs/client-hints.md#replay-contract) limits speculative work, and the worker can still retrieve or recompute missing blocks after placement.

**Proposed extension.** Estimate per-worker TTFT in time units to incorporate storage contention and the cost of missing blocks. One candidate objective is

```text
estimated_TTFT(w) =
    estimated_queue_wait(w)
  + visible_KV_fetch_or_recompute_cost(w)
  + estimated_uncached_prefill(w)
  + first_token_overhead(w)
  + contention_penalty(w)
```

Avoid counting recomputed prefill twice: model each missing segment as either retrieval or recomputation and include its cost once. Use actual matched prefix length and readiness, not a Boolean cache hit alone. Apply hard health/capacity constraints before scoring candidates. Prefer the lowest predicted deadline-adjusted cost, with deterministic tie breaking. A heuristic is acceptable initially; do not pretend model parameters are calibrated.

### Prefetch policies

**Implemented in simulation.** The [direct transfer study](docs/transfers.md) compares no hints, one-token warm-ups, bounded transfers and adaptive admission. Direct transfers recheck block availability and capacity before installation. The Python policy uses live snapshots and a configured lead estimate. The simulator still routes each final prompt independently.

**Implemented in simulation.** The [I/O study](docs/policies.md) checks write membership before transfer, budgets speculative reads across workers and compares client hints with a server predictor based on past requests. A separate demand-time rule prices retrieval and host staging against idle prefill. The experiment controls are opt-in.

**Future work.** Test the cost of directory checks, dynamic release of unused reservations, demand priority on the shared link and prefill estimates under load.

Keep per-worker and global caps on speculative bytes, concurrency, reservations, and outstanding hints. Coalesce identical compatible transfers. Prioritize demand over speculation, allow cancellation/expiry, and protect active request blocks. Use LRU as initial replacement reference; compare speculative-first eviction or priority tiers if measured contention warrants it. Evaluate cache reuse and route imbalance independently of prefetch effects.

### Consistency, security and failure handling

- Never reuse incompatible model, tokenizer, token sequence/positions, adapter, cache format, dtype or execution configuration.
- Tenant/session authorization is required for cache access. Cross-tenant reuse is disabled by default; only explicitly approved, isolated sharing policies may alter this.
- Metadata can be stale. Worker must verify actual blocks before using them; cache misses and invalidations are normal.
- Fail open to **correct computation**, not to unauthorized cache access. Cache/store timeout or corruption should trigger bounded recompute or normal failure according to the request deadline and load policy.
- Shared-cache failure can cause a recomputation surge. Apply bounded retries, backpressure, circuit breaking/coalescing and explicit overload behavior.
- Pin active data until safe release; avoid races between eviction, installation and demand acquisition. Use immutable blocks and atomic publication of readiness.
- Treat model activations as potentially sensitive; authenticate service traffic, protect storage in transit/at rest as relevant, cap TTL/tenant usage, avoid logging tokens/tensors and remove secrets from commits.
- Define behavior for client cancellation, dropped signals, worker restart, network partition, stale directory entries and corrupted transfers.

## 9. Experimental design and baselines

### Core comparison

| ID | Configuration | What it establishes |
| --- | --- | --- |
| A | Local KV caching on each worker; no shared storage, no proactive prefetch; ordinary load balancing | Realistic reference, including natural local prefix reuse |
| B | Local + shared external cache, on-demand retrieval; ordinary load balancing | Incremental benefit/cost of external cache reuse |
| C | Local-only prefetch/warming or session-affinity preparation without external shared storage | Whether early client signaling/local placement alone helps |
| D1 | Shared cache + synthetic warm-up + cache-aware routing | Original D, including speculative computation |
| D2 | Shared cache + dedicated KV read + cache-aware routing | Advance retrieval without speculative inference |
| D3 | D2 + adaptive transfer admission | Incremental effect of the admission rules |

C prepares a known prefix through the ordinary router with shared retrieval disabled. The B + hints control runs the same preparation with shared retrieval enabled. D1 adds cache-aware routing. Each warm-up uses a synthetic one-token generation that competes for resources. D2 and D3 compete for link bandwidth and KV capacity without generating tokens.

### Additional ablations for attribution

The [routing study](docs/routing.md) includes the first three comparisons below. It also sets the prefix weight to zero in a separate control to isolate queue scoring.

- B + cache-aware routing (no prefetch), isolating routing vs B.
- B + client-driven prefetch (ordinary routing, with target semantics explicitly defined), isolating prefetch vs B.
- D compared against each of those two configurations to isolate the remaining factor.
- Optional local-only cache-aware routing baseline for strong locality-based comparison.
- Optional no-cache diagnostic control only; never use it as the sole baseline because it exaggerates the benefit over existing modern engines.

Keep worker resources, workload trace, capacity constraints, model/service timing, offered load and measurement window fixed across comparisons. Describe whether memory budgets are fixed per tier versus total capacity; if adding storage creates extra infrastructure, measure it rather than implying identical total resource cost. Separate cold-start from warm-cache runs and state the warm-up policy.

### Workload and resource variables

Sweep one variable at a time for initial diagnosis, then use selected interaction tests.

| Axis | Examples (proposed, not fixed) |
| --- | --- |
| Workload topology | Independent prompts, multi-turn dialogues, shared system prompts, agent-like repeated prefixes |
| Clients / workers | Multiple concurrent synthetic sessions, 1/2/4+ simulated workers |
| Context / suffix / output length | Short and long prefixes, variable new input and generated token lengths |
| Prefix reuse ratio | No sharing, low, medium, high; exact prefix vs edited/mismatched prefix |
| Client behavior | Think/typing lead-time distribution, hint recall/coverage, final request arrival probability, abandonment, hint timing and duplication |
| Traffic | Low, near-saturation, overload, bursty arrivals; use open-loop arrival traces for saturation tests |
| Worker memory | Multiple finite cache budgets, pressure and eviction |
| Shared store | Multiple finite capacities, read/write rates, latency, throughput and warm/cold miss cases |
| Network | Bandwidth, RTT, concurrent flows, contention, jitter/loss if meaningful; explicitly model units and shared-link topology |
| Operational disturbance | Worker failure/restart, stale index, external cache timeout, cancellation, corrupted entries |
| Policy tuning | Admission budget, pin TTL, read vs recompute threshold, queue penalty, routing policy |

Use seeded synthetic trace generation; preserve exact arrival times, prefix identities, hint times, cancellations and expected request completions per variant. Avoid deriving load from the treatment's response pace when comparing saturation (coordinated omission). Include realistic request patterns and deliberately adversarial low-hit/late-hint scenarios. Calibrate network parameters against the target environment.

### Metrics and definitions

| Metric | Definition / interpretation |
| --- | --- |
| TTFT | Time from final inference request submission to first generated token received; also capture server-side TTFT and queue/cache/prefill components |
| TTFT p50/p95/p99 | Distribution over defined eligible requests, with sample count; explicitly report timeouts/errors separately and avoid survivor bias |
| TPOT | Time per output token after the first token, e.g. (last-token time - first-token time)/(output tokens - 1); exclude one-token requests from TPOT with count reported |
| ITL / E2E latency | Inter-token latency distribution and final completion time from request submission |
| Throughput | Completed requests/s, generated tokens/s and separately processed input/prefill tokens/s |
| SLO goodput | Requests per second satisfying agreed TTFT/TPOT or end-to-end SLO and successful completion |
| Redundant prefill work | Actual prefix tokens recomputed despite compatible previously computed cache state; distinguish miss due to eviction, placement or incompatibility; also count total prefill tokens and speculative compute |
| Request hit rate | Fraction of eligible requests with any usable KV reuse, with full/partial cases separately |
| Token/block hit rate | Reused eligible prefix tokens/blocks divided by eligible prefix tokens/blocks; separate local and remote hits |
| Prefetch coverage/recall | Real requests with a useful prior hint / eligible demand requests, plus useful prefetched tokens / reusable demand tokens where relevant |
| Prefetch precision | Fraction of completed speculative hints later used; separately useful prefetched bytes / total prefetched bytes |
| Prefetch timeliness | Fraction of useful speculative data ready by demand time; measure lead time and residual wait |
| Wasted prefetch | Bytes/compute transferred or produced speculatively but never consumed before expiry/release; track cancellations, redundant copies and evictions |
| Network IO | Read/write/prefetch bytes, per-request bytes, peak/mean throughput, contention and transfer wait |
| Memory/capacity | Local and external resident, pinned and reserved bytes; evictions, allocation failures, hit decay and peak/average occupancy |
| Routing | Per-worker request/queue distribution, preferred vs actual worker, locality, routing overhead, imbalance and stale directory rates |
| Resource/cost | GPU or simulated service busy time, CPU/store/network overhead, throughput at fixed SLO; measured and modeled values explicitly distinguished |
| Reliability/correctness | Errors, timeouts, fallback success, invalid hit rejection, same-model output/logit checks where possible |

Prefetch timing: measure from hint arrival, but **do not** redefine request TTFT to begin at hint arrival. Report both user-perceived request latency and pre-submission work. Lower p99 achieved by rejecting more demand, counting only fast successes, overprovisioning infrastructure, or hiding speculative cost is not sufficient.

### Cost model

Use estimates until real infrastructure measurements are available. For a fixed experiment window:

```text
total_serving_cost =
    accelerator_allocated_hours * accelerator_hourly_rate
  + CPU_or_gateway_hours * CPU_hourly_rate
  + external_cache_capacity_time * storage_unit_rate
  + chargeable_network_bytes * network_unit_rate
  + other_incremental_infrastructure_cost

cost_per_million_tokens =
    total_serving_cost / successful_generated_tokens * 1_000_000
```

Avoid double-counting bundled VM components; use the billing basis for each deployment. Also report cost/request and a fixed input/output workload or input/output units separately. GPU busy seconds are a resource-efficiency proxy, not necessarily billable GPU seconds. At fixed allocation, lower compute alone may not reduce spend; demonstrate higher sustainable goodput or fewer allocated resources at the same demand and SLO. For simulator-only results, document unit cost assumptions and provide sensitivity analysis, not a claim of actual savings.

### Benchmark hygiene

- Use fixed model/revision, tokenizer, execution assumptions, sampling/seed policy, workload trace, software versions, worker allocation, and measurement definitions.
- Predefine SLO thresholds and stopping rules after baseline characterization; do not choose a threshold retrospectively to favor a treatment.
- Repeat seeded runs and report uncertainty (e.g. intervals across runs), sample counts and dispersion. Tail quantiles require adequate observations.
- Archive raw per-request events, configuration, commit/version, seed, warm-up, simulator/timing assumptions, machine/environment metadata, scripts and summaries.
- Use matching offered load across conditions and sweep load to determine maximum sustainable SLO goodput. Track queue growth, failures and dropped demand.
- Present trade-off plots: TTFT tail vs offered load, useful/recomputed work, network bytes, memory pressure, and benefit vs lead time/bandwidth; include cases where prefetch degrades performance.
- CPU numerical validation must compare deterministic greedy generation or logits within an explicitly justified tolerance (dtype/backend differences can affect ties). Report exact compatibility, prefix handling and any differences; do not require byte-identical floats across devices without justification.

## 10. Testing and functional requirements

The first MVP should satisfy these acceptance criteria (proposed):

- A reproducible GPU-free run starts from documented commands, supports at least two simulated workers, and accepts a deterministic workload trace.
- Ordinary demand requests work without hints. The project can switch caching, routing and prefetch policies independently.
- Capacity limits and eviction are actually enforced (not just reported). Demand work can progress under bounded speculative load.
- A successful hint for a valid compatible prefix can warm/prepare a worker before demand. The final request can consume that state, and a late/missed hint falls back correctly.
- External cache allows a worker with no local matching prefix to obtain compatible state produced by another worker.
- Cache-aware routing makes an observable, deterministic locality/queue trade-off on a contrived test case.
- Incorrect prefix/namespace/model, stale location, missing blocks, timeout or checksum failure never produces incorrect or unauthorized reuse.
- Counters/timings reconcile: bytes are counted once at the relevant transfer boundary; reservations/pins are released on cancellation, completion and failures; partial/full hits and recomputation are observable.
- The four core variants and selected ablations can be run with the same trace; outputs include p95/p99 TTFT, compute proxy, network usage, hit/prefetch metrics and throughput.
- Unit tests cover key identity, routing, admission, deduplication, eviction/pinning, deadlines and fallback; integration tests cover cross-worker reuse, cancellation, stale metadata, cache outage and resource contention.
- CPU real-tensor validation is a subsequent milestone, not a prerequisite for implementing the simulator.

Define numerical performance targets after measuring the baseline.

## 11. Repository structure and coding conventions

The [architecture guide](docs/architecture.md) maps current modules and future milestones.
Keep simulator-specific details in adapters. The [baseline protocol](docs/baseline.md)
defines the current workload, capacity check, and measurement limits.

Suggested engineering defaults:

- Keep routing and prefetch policies independent of the Python HTTP layer so the simulator can exercise the same logic directly.
- Use Python for simulator adapters, real-tensor validation, workload generation and analysis.
- First select and inspect a simulator's supported runtime/control interfaces. Do not assume it exposes a vLLM-compatible remote cache API. Keep worker interactions behind a minimal interface and implement a deterministic fake for policy unit tests.
- Favor isolated components and narrow dependency interfaces over distributed infrastructure at the first milestone. In-process state is sufficient for a deterministic harness; add actual processes/network boundaries when studying transfer/coordination effects.
- Use versioned, typed configuration with safe defaults; document units (bytes vs GiB, ms vs s, bits/s vs bytes/s).
- Use deterministic time in policy tests or an injectable clock. Avoid sleep-based race tests where possible. Make concurrent metadata updates safe.
- Introduce structured logs and metrics at lifecycle boundaries; do not attach high-cardinality request IDs to aggregate Prometheus labels (use logs/traces for correlation).
- Add reproducible commands to README, dependency/version locks where supported, formatting/linting, unit/integration tests and documented experiment configs. Keep generated data and secrets out of Git.
- Avoid unnecessary dependency churn, GPU-only assumptions, and expensive cloud provisioning. Do not invent engine APIs, external benchmark results, or project history.

## 12. Project status and pending tasks

### Research plan

- [x] Define the research question and GPU-free starting point.
- [x] Outline the proposed architecture and evaluation metrics.
- [x] Identify candidate tools and experimental baselines.

### Pending implementation tasks

- [x] Pin BLIS, replay a seeded CPU workload, and document fidelity limits.
- [x] Define the trace, backend, and per-request result contracts for variant A.
- [x] Define shared-cache and directory interfaces for variant B.
- [x] Run a deterministic local-cache baseline with two workers and verify sensitivity to KV capacity.
- [ ] Build repeatable workload driver with prefix trees, hint timing/abandonment and open-loop arrivals.
- [x] Replay multiple clients with independent hint timing, per-client quotas, expiry, cancellation and private or public prefixes. Prefix trees remain open.
- [x] Save the input trace, native simulator files, normalized request rows and summary for replay.
- [x] Display [human-readable reports](docs/runbook.md#read-the-report) and compare saved runs on the same trace. Possible cross-worker misses are inferred from request history. Cache residency remains unverified.
- [x] Simulate bounded shared KV storage, directory lookups and timed transfers. Verify cross-worker reads, stale entries and fallback on rejected or invalid data. [Protocol and limits](docs/shared-cache.md)
- [x] Demonstrate [cross-client reuse and retrieval away from a busy worker](docs/client-hints.md) and measure signal costs under sustained load.
- [ ] Expose authenticated HTTP endpoints for live inference and prefetch.
- [x] Implement [cache-aware routing](docs/routing.md) and bounded hint scheduling. Test deterministic placement, missing KV events, private prefixes, competing clients and busy workers.
- [x] Implement [direct and adaptive transfers](docs/transfers.md). Verify real simulated block installation, link contention, authorization, expiry, cancellation and demand fallback against matched controls.
- [x] Compare A–D3 and routing controls at [five shared capacities](docs/capacity.md) with paired seeds, transfer availability, incremental reuse, timing and traffic.
- [x] Test [prefix lengths, sharing, repeated sessions and imperfect hints](docs/prefixes.md). Compare a history-only predictor and a calibrated speculative admission rule. Repeat the 512- and 1024-token comparisons on ten additional seeds.
- [x] Test [write filtering, equal prefetch limits and retrieval versus recomputation](docs/policies.md). Compare both predictors under 256 and 64 MiB/s limits. Check storage choices on matched Gen4, Gen3 and SATA workloads.
- [ ] Extend the study to workload and resource sweeps. Analyze tail latency, redundant work, sustainable goodput and network/cache costs.
- [x] Freeze simulated demand decisions after the [held-out comparison](docs/policies.md#final-demand-decision).
- [x] Validate [KV serialization, transfer and resumed inference](docs/hardware.md) with a small CPU model.
- [ ] Review related research and technical implementations; document novelty/limitations without unverified claims.
- [x] Implement the [two-worker serving experiment](docs/serving.md) and test HTTP contracts, host preflight, isolation checks and reporting offline.
- [ ] Run the serving experiment on approved GPU resources, reproduce results and review them before marking findings official.
- [ ] After official results, prepare an installable release candidate for production operation.
- [ ] Prepare the public release tree and archive research materials independently.

## 13. Roadmap

| Phase | Deliverable | Exit condition |
| --- | --- | --- |
| 0 — Establish project | Repository inventory, README, versioned experiment plan, simulator choice/ADR | GPU-free smoke test; exact baseline and workload plan documented |
| 1 — Baseline | Simulated worker queues, local KV allocator, conventional routing, workload generator, metrics | Repeatable reference runs; finite resource constraints verified |
| 2 — Shared cache | Capacity-bounded external cache, directory, transfer model, demand retrieval | Cross-worker prefix reuse demonstrated; fallback and integrity tests pass |
| 3 — Client signal | Python gateway with asynchronous prefetch, hint admission, expiry, and cancellation | An early hint improves readiness in a controlled test. Inference still works when hints are missing, late, or cancelled. |
| 4 — Cache-aware routing | Locality/queue-aware policy, resource caps, policy switches | Deterministic routing tests and independent feature ablations |
| 4.1 — Direct reads | Asynchronous shared KV transfer without inference | Actual worker cache reuse, bounded storage and shared-link timing |
| 4.2 — Adaptive admission | Online Python decision policy with per-hint diagnostics | Matched comparison including rejected and competing hints |
| 5 — Research experiments | Baselines A–D plus attribution runs; parameter sweeps, raw data, plots and cost sensitivity | Reproducible conclusions, uncertainty and negative cases documented |
| 6 — CPU validation | Qwen small-model tensor reuse/transport proof of concept | Correct resumed inference or documented compatibility limits; measured serialization/transfer separately |
| 7 — GPU validation | Pinned Qwen, Dynamo, vLLM and LMCache experiment | Reproduce and review measured results on approved hardware |
| 8 — Production readiness | Installable package, quickstart, stable gateway, deployment and operational guides | A new operator can install, deploy, verify, upgrade and roll back a release candidate |
| 9 — Official repository cleanup | Preserve reproducibility, retire intermediate files and simplify the release tree | The research archive reproduces prior results and a clean clone passes the release checklist |

The CPU test is independent of BLIS and the GPU stack. Milestones 8 and
9 are deferred until the research results are official. The
[release roadmap](docs/release-roadmap.md) defines acceptance checks
and references LMCache's installation and quickstart structure.

## 14. Research gap and literature review

Study how the timing of client hints affects shared KV reuse and worker selection under resource constraints. Compare the proposed design with existing prefetch mechanisms, including LMCache where applicable. Verify any novelty claims against primary sources.

Relevant topics include attention and RoPE, continuous batching, FlashAttention, PagedAttention, prefix caching, KV offloading/prefetch, GQA/MQA, speculative decoding, disaggregated prefill/decode and cache-aware scheduling.

Review primary papers/documentation for vLLM/PagedAttention, FlashAttention, LMCache, Mooncake, llm-d and its simulator, BLIS, Vidur, and related proactive prefix caching/routing systems. Verify exact names, versions, interfaces and publication claims before using them. Record authors/title/year/URL, assumptions, cache tiers, prefetch trigger, scheduling policy, baseline and limitations in a literature matrix.

[LLM-Prefetch](https://ieeexplore.ieee.org/abstract/document/11477382) motivates explicit frontend signals. See the [experiment notes](docs/client-hints.md#relationship-to-llm-prefetch) for the published result, its scope and which comparisons KVCue measures independently.

**Next step** — Use the [serving runbook](docs/runbook.md#15-run-the-two-worker-serving-experiment)
on approved GPU hardware. Compare shared routing with no hints, a server
predictor and client hints. Record actual reuse after host preparation
for both public prefixes and busy workers. Sustainable goodput and
monetary cost remain open.
