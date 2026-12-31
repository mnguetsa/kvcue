# KVCue: Client-Driven KV Cache Prefetching and Cache-Aware Routing for Distributed LLM Serving

**Research status · 31 December 2026**

KVCue tested whether telling a serving system that a client is composing
a follow-up can reduce time to first token (TTFT). An expiring hint
identifies an authorized prefix without sending unfinished text.

The [findings](docs/findings.md) explain the negative result and its
exceptions. Hints sometimes improved a shared-cache baseline, but the
A100 studies did not establish a repeatable advantage over the best
hint-free comparisons. Keep the software experimental. A production
release and independent replication remain open.

## What was measured

- [BLIS simulations](docs/simulation/runbook.md) tested local and shared
  storage, direct transfers, one-token warming, routing and cost controls.
- [Component checks](docs/serving/runbook.md#check-the-components-without-gpus)
  tested tensor reuse, scope isolation and routing on smaller systems.
- [Three A100 studies](docs/data/a100.csv) separated shared host prefetch,
  private-cache warming and advance scheduling. The last two used no
  shared KV store. The [wider comparison matrix](docs/serving/worker-local.md#planned-serving-comparisons)
  remains a proposal.

## Working in this repository

Use [the runbook](docs/runbook.md) for reproduction and
[the architecture guide](docs/architecture.md) for module boundaries.
The [original research plan](docs/archive/research-plan.md) and
[deferred release plan](docs/archive/release-roadmap.md) preserve earlier
proposals and decisions.

- Use Python for the control plane. Keep experiments runnable locally
  by default. Physical validation requires an approved host and budget.
- Use synthetic workloads or approved public data. Preserve private
  scopes and never expose unfinished text, credentials or host identifiers.
- Keep raw runs and generated outputs outside Git. Only publish reviewed
  aggregate measurements and the code that derives them.
- Pair identical demand schedules, account for speculative work and
  report effects on requests without hints. Keep simulations, observed
  hardware measurements and hypotheses distinct.
