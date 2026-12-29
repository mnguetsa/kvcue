"""Reconcile client signals against measured worker placement, timing and local reuse."""

from collections import Counter
from dataclasses import asdict, dataclass

from kvcue.contracts import Result, Trace
from kvcue.gateway.signals import Gateway, Ticket


@dataclass(frozen=True)
class ReadStats:
    read_bytes: int = 0
    cross_client_bytes: int = 0
    disk_tokens: int = 0


def _outcome(
    t: Ticket, trace: Trace, ready: int | None, job: Result | None, demand: Result | None
) -> str:
    if t.reason != "demand":
        return t.reason
    actual = trace.requests[t.demand_id]
    if t.prefix != (actual.prefix_group, actual.prefix_tokens):
        return "mismatch"
    if not job or ready is None or ready >= demand.arrival_us:
        return "late"
    if demand.status != "completed":
        return "failed_demand"
    if job.worker != demand.worker:
        return "other_worker"
    if demand.local_tokens < actual.prefix_tokens:
        return "not_resident"
    return "local_match"


def _backlog(rows: list[Result], worker: str | None, now: int) -> tuple[int, int]:
    # Retrospective demand counts. No routing or admission decision sees these values.
    outstanding = waiting = 0
    for r in rows:
        if (
            r.worker == worker
            and r.e2e_us is not None
            and r.arrival_us < now < r.arrival_us + r.e2e_us
        ):
            outstanding += 1
            if r.scheduling_delay_us is not None and now < r.arrival_us + r.scheduling_delay_us:
                waiting += 1
    return outstanding, waiting


def observe(
    trace: Trace,
    gateway: Gateway,
    rows: list[Result],
    jobs: dict[int, Result],
    reads: dict[int, ReadStats],
) -> tuple[dict, list[dict]]:
    demand = {r.request_id: r for r in rows}
    events = []
    for t in gateway.tickets.values():
        job = jobs.get(t.job_id)
        req = demand.get(t.demand_id)
        source = demand.get(t.source_id) if t.prefix else None
        ready = None
        if job and job.status == "completed":
            ready = job.arrival_us + job.e2e_us
        outcome = _outcome(t, trace, ready, job, req)
        event = {
            **asdict(t),
            "outcome": outcome,
            "ready_us": ready,
            "source_worker": source.worker if source else None,
            "demand_worker": req.worker if req else None,
            "demand_ttft_us": req.ttft_us if req else None,
            "demand_local_tokens": req.local_tokens if req else None,
            **asdict(reads.get(t.job_id, ReadStats())),
        }
        if job:
            event.update(
                worker=job.worker,
                dispatch_us=job.arrival_us,
                status=job.status,
                external_tokens=job.external_tokens,
                local_tokens=job.local_tokens,
            )
            for name, worker in (("source", source.worker), ("target", job.worker)):
                busy, waiting = _backlog(rows, worker, job.arrival_us)
                event[name + "_outstanding"] = busy
                event[name + "_awaiting_schedule"] = waiting
        events.append(event)
    completed = [j for j in jobs.values() if j.status == "completed"]
    return {
        "limits": asdict(gateway.limits),
        "signals": len(trace.hints),
        "clients": len({h.client_id for h in trace.hints}),
        "unique": len(events),
        "admitted": sum(t.prefix is not None for t in gateway.tickets.values()),
        "dispatched": len(jobs),
        "completed": len(completed),
        "outcomes": dict(Counter(e["outcome"] for e in events)),
        "read_bytes": sum(e["read_bytes"] for e in events),
        "cross_client_bytes": sum(e["cross_client_bytes"] for e in events),
        "cross_client_matches": sum(
            e["outcome"] == "local_match" and e["cross_client_bytes"] > 0 and e["disk_tokens"] > 0
            for e in events
        ),
        "unmatched_read_bytes": sum(
            e["read_bytes"] for e in events if e["outcome"] != "local_match"
        ),
        "external_tokens": sum(j.external_tokens for j in completed),
        "computed_prompt_tokens": sum(
            j.prompt_tokens - j.local_tokens - j.external_tokens for j in completed
        ),
        "output_tokens": len(completed),
    }, events
