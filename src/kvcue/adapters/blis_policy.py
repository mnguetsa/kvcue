"""Policy callbacks before the native tier manager submits a transfer."""

import json
from dataclasses import asdict
from pathlib import Path

from kvcue.cache.shared import Key, SharedCache
from kvcue.gateway.io_policy import IOPolicy, SpeculativeBudget

POLICY_VERSION = "kvcue-policy-v1"


class PolicyBridge:
    def __init__(self, config: IOPolicy):
        self.config = config
        self.budget = SpeculativeBudget(config)
        self.events = []

    def handle(self, msg: dict, cache: SharedCache) -> dict:
        if msg["op"] == "write_check" and self.config.filter_writes:
            # Only completed publications count. A lookup never refreshes LRU.
            skip = [cache.contains(Key(msg["model"], msg["root"], k)) for k in msg["keys"]]
            self.events.append(
                dict(
                    op="write_check",
                    worker=msg["worker"],
                    request=msg["request"],
                    now_us=msg["now_us"],
                    blocks=len(skip),
                    skipped=sum(skip),
                    block_bytes=msg["block_bytes"],
                )
            )
            return {"skip": skip}
        if msg["op"] == "demand":
            decision = self.config.decide(
                **{k: msg[k] for k in ("blocks", "read_us", "readers", "stage_us", "staging")}
            )
            self.events.append({**msg, **decision})
            return {"fetch": decision["fetch"]}
        raise ValueError("unexpected BLIS policy callback")

    def finish(self, directory: Path, read_bytes: int) -> dict:
        if self.budget.spent != read_bytes:
            raise ValueError("speculative bytes differ from charges at dispatch")
        with (directory / "policy.jsonl").open("w", encoding="utf-8") as stream:
            for event in self.events:
                print(json.dumps(event), file=stream)
        return summarize_policy(self.config, self.events, read_bytes)


def summarize_policy(config: IOPolicy, events: list[dict], spent: int) -> dict:
    writes = [e for e in events if e["op"] == "write_check"]
    demand = [e for e in events if e["op"] == "demand"]
    return dict(
        version=POLICY_VERSION,
        **asdict(config),
        checked_bytes=sum(e["blocks"] * e["block_bytes"] for e in writes),
        skipped_bytes=sum(e["skipped"] * e["block_bytes"] for e in writes),
        fetch_decisions=sum(e["fetch"] for e in demand),
        recompute_decisions=sum(not e["fetch"] for e in demand),
        speculative_bytes=spent,
    )
