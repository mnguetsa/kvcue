# Milestones 4.1 and 4.2 · Direct KV reads and adaptive admission

A worker can fetch a prefix from another worker's published KV before the
client submits a request. **On the busy-worker trace, this reduced time to
first token (TTFT) by 7.380 ms without speculative inference.** Under
sustained traffic the change in p95 went in both directions. Most reserved
hints either already had a local copy or lacked enough shared blocks.

[Run these experiments](shared-experiments.md#10-test-direct-kv-transfers) with the
[study script](../../scripts/study_transfers.py). All numbers are simulated.

## What changes between runs

All four modes use the same extended BLIS executable, two simulated vLLM
workers, the [shared-cache budgets](shared-cache.md) and the [cache-aware
demand router](routing.md). The study holds demand IDs, prompts, lengths
and arrival times fixed.

| Mode | Work before demand |
| --- | --- |
| `off` | Ignore the hints. This is B with cache-aware routing. |
| `warmup` · D1 | Submit a [one-token inference](client-hints.md#replay-contract) through llm-d. A miss can trigger computation. |
| `transfer` · D2 | Read only missing full blocks if the selected worker can fit them and the store contains all of them. |
| `adaptive` · D3 | Apply additional checks for contention, memory, locality and expected notice before issuing the same read. |

### How a dedicated read works

1. The [gateway](../../src/kvcue/gateway/signals.py) checks the source
   reference and permissions. Private prefixes remain scoped to a client.
   Only allowlisted public prefixes can cross clients. The same reservation
   policy applies to D1–D3, with one per client, two total, at most 512
   prefix tokens and a one-second lifetime cap.
2. After 1 ms, the [BLIS extension](../../scripts/blis/transfer.patch) derives
   native block keys from the already submitted prefix. The Python
   [policy](../../src/kvcue/gateway/admission.py) ranks workers using the
   configured routing weights on current running plus waiting requests,
   waiting queue depth and the fraction of complete blocks present. The
   first worker wins ties. A fully local target needs no read. An incomplete
   shared set, insufficient worker capacity or a sub-block prefix also
   ends the attempt without speculative computation.
3. An approved read competes in the same BLIS link arbiter as demand
   reads. The [storage bridge](../../src/kvcue/adapters/blis_transfer.py)
   revalidates the files on completion. An expired or cancelled transfer
   still consumes bandwidth if it started. It cannot install after its
   deadline. A changed local dependency or insufficient space at completion
   also prevents installation.
4. The destination allocates the remaining blocks from the native vLLM
   pool, publishes KV events and releases its references. The blocks may
   be evicted. At submission llm-d independently chooses a worker, which
   checks the actual prefix and can retrieve or recompute missing KV.
   The native request trace contains only demand in D2 and D3.

The [prefix study](prefixes.md) exposed an event-ordering bug in the
original BLIS extension. When the pool has pending events from an engine
batch, version 2 appends the installation events to that batch so the
router sees parent blocks before their children. On an idle pool, the
installation publishes immediately. A block can therefore be installed
before the router learns about it. The simulator patch includes tests
for both paths. Run `make setup-transfer` to upgrade a version 1 build.

The policy has no access to the actual future demand time. The replay
engine uses the linked demand, cancellation or expiry as the cutoff for
installation. For comparability with D1, gateway reservations are held to
their original cutoff even when a read is skipped or completes early.
This limits how many later hints get considered.

### Additional checks in D3

The rules are deterministic heuristics. They apply after selecting the
target, in the order shown. A skip leaves final demand intact.

| Reason in `raw/hints.jsonl` | Why the policy skips the read |
| --- | --- |
| `queued` | The target already has waiting requests. |
| `headroom` | The read would leave less than one more prefix of reclaimable space. |
| `nearby_copy` | A worker holds all blocks, has no queue and has at most one more active request than the target. |
| `link_busy` | Another flow is using a link on this read's path. |
| `short_lead` | The estimated copy cannot finish inside the expected notice minus the dispatch delay. |

The cost estimate multiplies the BLIS time on an idle link by one plus
the largest number of competing flows on any link along the route. The
study uses 100 ms as the expected notice on controlled traces and the
scenario's nominal notice for generated workloads. The CLI allows the
estimate to differ from actual notice.

## Controlled results

- **[Two clients](../../configs/traces/multi-client.json).** Both prefixes
  are already on suitable workers. D1 records two local matches. D2
  and D3 avoid both jobs and achieve the same 37.064 ms per follow-up.
- **[Busy source](../../configs/traces/busy-worker.json).** Worker 0 has
  eight running requests and four waiting. Worker 1 reads 16 private
  blocks (40 MiB) from 401.000 to 406.992 ms. Demand arrives at 601 ms
  and reuses 256 tokens locally. Without hints it reads the same bytes
  after submission. TTFT falls from 44.444 to 37.064 ms. All-demand p95
  stays at 1,284.906 ms because of the background burst.
- **[One popular prefix](../../configs/traces/hot-prefix.json).** Three
  clients signal for the same public prefix. One reservation finds a
  local copy and two duplicates are suppressed. Demand can still move.
- **[Competing reads](../../configs/traces/competing-reads.json).** Two
  clients signal for different prefixes published by a third. D2 reads
  80 MiB. Both reads take 10.984 ms as they overlap on the shared link.
  D3 skips the second read and the first takes 5.992 ms. The first
  follow-up stays at 36.113 ms. The second rises from 65.668 to 69.501 ms.
  This is a case where saving bandwidth costs one client time.

## Five-seed comparison

The full study includes 16 controlled and 40 sustained replays. All 40,172
demand requests completed with zero demand preemptions. Each sustained run
assigns 1,000 requests to eight clients. For each lead time compare each
mode to `off` on the same seed. The ranges below are minimum and maximum
changes across seeds 42–46. Negative changes mean lower latency. The same
five demand traces are reused across lead times.

| Mode | p95 change with 100 ms notice | p95 change with 200 ms notice |
| --- | ---: | ---: |
| D1 · Warm-up | +0.414 to +5.421 ms | +4.227 to +10.923 ms |
| D2 · Direct | −1.693 to +1.714 ms | −1.878 to +5.331 ms |
| D3 · Adaptive | −1.202 to +1.714 ms | −1.878 to +5.331 ms |

**Where the 100 ms hints went.** Of 4,633 signals, 2,305 met a gateway
capacity limit and 244 were duplicates. D2 checked 2,084 reservations.
Of these, 1,008 already had a local copy and 1,027 lacked at least one
required shared block. Only 49 reads started. Three failed revalidation,
21 installed on a different worker from final demand, and 25 matched
locally. Sixteen of those matches used KV published by another client.

| 100 ms notice, totals over five seeds | Off | D1 | D2 | D3 |
| --- | ---: | ---: | ---: | ---: |
| Extra speculative prompt tokens computed on completed jobs | 0 | 208,599 | 0 | 0 |
| Change in demand tokens reused locally | 0 | +249,456 | −3,296 | +656 |
| Change in demand tokens needing prefill | 0 | −246,160 | +6,528 | +2,896 |
| All shared reads, MiB | 4,557.5 | 5,572.5 | 5,495 | 5,535 |
| Speculative reads, MiB | 0 | 1,320 | 1,760 | 1,730 |
| Speculative reads without a linked local match, MiB | 0 | 1,302.5 | 857.5 | 890 |

A local match means preparation finished before demand and the same worker
reused the prefix. Direct mode counts complete blocks. The difference in
demand tokens versus `off` includes changed routing and eviction for all
clients. An unmatched read could benefit a later request. The unmatched
volume is a proxy for wasted traffic. D1 excludes the computation of
timed-out warm-ups from the completed-job count.

## Limits

This is a simulated direct storage-to-device read into one full-attention
KV group with one block per file. The model charges the shared device
link, checks reclaimable GPU space and allocates on completion. It assumes
no extra host staging, GPU copy stream or RPC overhead on this path.
Ordinary demand misses still use BLIS's tiered connector. Direct admission
observes live worker state, while llm-d uses its own sampled metrics and
KV events for demand. D1 and D2 therefore differ in target selection and
data movement as well as speculative compute. D2 versus D3 isolates the
extra admission checks. None of these timings establish hardware speedup.
