"""Direct shared-to-GPU copies on the BLIS clock, separate from inference rows."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from kvcue.adapters.blis_storage import SharedConfig, StorageBridge
from kvcue.cache.shared import Key
from kvcue.contracts import Result, Trace
from kvcue.gateway.admission import Candidate, choose
from kvcue.gateway.signals import Gateway

TRANSFER_VERSION = "kvcue-transfer-v2"


class TransferBridge(StorageBridge):
    def __init__(
        self,
        config: SharedConfig,
        clients: dict[str, str],
        gateway: Gateway,
        mode: str,
        weights: dict[str, int],
        expected_lead_ms: int,
        recompute_us_per_block: int | None = None,
    ):
        super().__init__(config, clients)
        self.gateway = gateway
        self.mode = mode
        self.weights = weights
        self.expected_lead_ms = expected_lead_ms
        self.recompute_us_per_block = recompute_us_per_block
        self.records: dict[str, dict] = {}
        self.pending: dict[str, int] = {}

    def prepare(self, directory: Path) -> int:
        # End is an expiry interrupt for the simulator. The admission policy
        # only gets a configured estimate, never a future submission timestamp.
        schedule = defaultdict(list)
        last = 0
        for i, t in enumerate(self.gateway.tickets.values()):
            job = f"transfer_{i}"
            event = self.records[job] = asdict(t)
            start = t.arrival_us + self.gateway.limits.dispatch_us
            if t.prefix is None or start >= t.end_us:
                event["decision"] = t.reason
                continue
            self.clients[job] = t.client_id
            event.update(transfer_id=job, dispatch_us=start)
            schedule[f"request_{t.source_id}"].append(
                dict(id=job, at=start, end=t.end_us, tokens=t.prefix[1])
            )
            last = max(last, t.end_us)
        (directory / "transfers.json").write_text(json.dumps(schedule, indent=2) + "\n")
        return last

    def _dispatch(self, job: str, msg: dict) -> int:
        e = self.records[job]
        if e.get("dispatch_us") != msg["now_us"] or "decision" in e:
            raise ValueError("unexpected BLIS hint dispatch")
        width = msg["width"]
        blocks = e["prefix"][1] // width
        if not blocks:
            e["decision"] = "no_full_block"
            return -1
        workers = []
        for raw in msg["candidates"]:
            keys = raw["keys"] or []
            available = sum(self.cache.contains(Key(msg["model"], msg["root"], p)) for p in keys)
            if self.config.fault == "offline":
                available = 0
            workers.append(
                Candidate(
                    **{k: v for k, v in raw.items() if k != "keys"},
                    missing=len(keys),
                    available=available,
                )
            )
        limits = self.gateway.limits
        decision = choose(
            workers,
            blocks,
            self.weights,
            adaptive=self.mode == "adaptive",
            budget_us=self.expected_lead_ms * 1000 - limits.dispatch_us,
            recompute_us_per_block=self.recompute_us_per_block,
        )
        w = workers[decision.index]
        if self.recompute_us_per_block is not None:
            e["recompute_us"] = w.missing * self.recompute_us_per_block
        e.update(
            decision=decision.reason,
            worker=w.worker,
            estimated_us=decision.estimated_us,
            candidates=[asdict(c) for c in workers],
            block_tokens=width,
        )
        if decision.reason != "transfer":
            return -1
        # A cancelled read can still consume bandwidth after its ticket expires.
        if any(
            self.records[k]["prefix"] == e["prefix"]
            and (self.clients[k] == e["client_id"] or e["prefix"][0] in self.gateway.public)
            for k in self.pending
        ):
            e["decision"] = "duplicate"
            return -1
        if (
            len(self.pending) >= limits.slots
            or sum(self.pending.values()) + w.missing * width > limits.prefix_tokens
            or any(self.clients[k] == e["client_id"] for k in self.pending)
        ):
            e["decision"] = "in_flight_limit"
            return -1
        e.update(requested_bytes=w.missing * msg["block_bytes"])
        if self.policy and not self.policy.budget.reserve(msg["now_us"], e["requested_bytes"]):
            e["decision"] = "bandwidth"
            return -1
        self.pending[job] = w.missing * width
        return decision.index

    def handle(self, msg: dict) -> tuple[dict, dict | None]:
        job = msg.get("request")
        if msg["op"] == "dispatch":
            return {"index": self._dispatch(job, msg)}, None
        if msg["op"] == "read" and job in self.records:
            e = self.records[job]
            if (
                job not in self.pending
                or msg["worker"] != e["worker"]
                or msg["submitted_us"] != e["dispatch_us"]
                or self.read_bytes[job]
            ):
                raise ValueError("unexpected BLIS speculative read")
        if msg["op"] == "land":
            if job not in self.pending:
                raise ValueError("unscheduled BLIS transfer")
            e = self.records[job]
            installed = msg["installed"] * e["block_tokens"]
            if (
                self.read_bytes[job] != e["requested_bytes"]
                or not 0 <= installed <= self.pending[job]
                or msg["now_us"] < e["dispatch_us"]
                or (installed > 0) != (msg["status"] == "installed")
                or (installed and msg["now_us"] >= e["end_us"])
            ):
                raise ValueError("inconsistent BLIS transfer completion")
            del self.pending[job]
            e.update(land_us=msg["now_us"], status=msg["status"], installed_tokens=installed)
            if installed:
                e["ready_us"] = msg["now_us"]
            return {}, None
        return super().handle(msg)

    @staticmethod
    def _outcome(e: dict, trace: Trace, row: Result | None) -> str:
        if e["decision"] != "transfer":
            return e["decision"]
        if e["reason"] == "cancelled" and e["status"] == "expired":
            return "cancelled"
        if e["status"] != "installed":
            return e["status"]
        if e["reason"] != "demand":
            return e["reason"]
        if row is None or row.status != "completed":
            return "failed_demand"
        demand = trace.requests[row.request_id]
        if e["prefix"] != (demand.prefix_group, demand.prefix_tokens):
            return "mismatch"
        if row.worker != e["worker"]:
            return "other_worker"
        if row.local_tokens < demand.prefix_tokens // e["block_tokens"] * e["block_tokens"]:
            return "not_resident"
        return "local_match"

    def finish(self, trace: Trace, rows: list[Result], directory: Path) -> dict:
        if self.pending or any("decision" not in e for e in self.records.values()):
            raise ValueError("BLIS lost a transfer event")
        demand = {r.request_id: r for r in rows}
        if set(demand) != set(range(len(trace.requests))) or len(rows) != len(demand):
            raise ValueError("direct transfers must preserve exactly the demand requests")
        with (directory / "hints.jsonl").open("w", encoding="utf-8") as out:
            for job, e in self.records.items():
                row = demand.get(e["demand_id"])
                e.update(
                    outcome=self._outcome(e, trace, row),
                    read_bytes=self.read_bytes[job],
                    cross_client_bytes=self.cross_client_bytes[job],
                    source_worker=demand[e["source_id"]].worker if e["prefix"] else None,
                    demand_worker=row.worker if row else None,
                    demand_local_tokens=row.local_tokens if row else None,
                    demand_ttft_us=row.ttft_us if row else None,
                )
                print(json.dumps(e), file=out)
        events = list(self.records.values())
        decisions = Counter(e["decision"] for e in events)
        return dict(
            mode=self.mode,
            version=TRANSFER_VERSION,
            limits=asdict(self.gateway.limits),
            expected_lead_ms=self.expected_lead_ms
            if self.mode == "adaptive" or self.recompute_us_per_block is not None
            else None,
            **(
                {"recompute_us_per_block": self.recompute_us_per_block}
                if self.recompute_us_per_block is not None
                else {}
            ),
            signals=len(trace.hints),
            unique=len(events),
            clients=len({h.client_id for h in trace.hints}),
            admitted=sum(e["prefix"] is not None for e in events),
            decisions=dict(decisions),
            dispatched=decisions["transfer"],
            completed=sum("ready_us" in e for e in events),
            outcomes=dict(Counter(e["outcome"] for e in events)),
            read_bytes=sum(e["read_bytes"] for e in events),
            cross_client_bytes=sum(e["cross_client_bytes"] for e in events),
            unmatched_read_bytes=sum(
                e["read_bytes"] for e in events if e["outcome"] != "local_match"
            ),
            cross_client_matches=sum(
                e["outcome"] == "local_match" and e["cross_client_bytes"] > 0 for e in events
            ),
            installed_tokens=sum(e.get("installed_tokens", 0) for e in events),
            output_tokens=0,
            computed_prompt_tokens=0,
        )
