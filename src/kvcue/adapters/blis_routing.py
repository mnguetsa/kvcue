"""Configure BLIS's embedded llm-d router. Routing stays on the simulator clock."""

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from string import Template

from kvcue.contracts import Result

# Weights on the native normalized scores, independent of storage and client signals.
POLICIES = {
    "load-only": {"active": 1},
    "load-queue": {"active": 3, "queue": 1, "prefix": 0},
    "cache-aware": {"active": 3, "queue": 1, "prefix": 2},
    "locality-first": {"active": 3, "queue": 1, "prefix": 6},
}


@dataclass(frozen=True)
class Routing:
    name: str = "load-only"
    kv_event_delay_us: int = 0
    explain: bool = False
    affinity_clients: tuple[str, ...] = ()

    def __post_init__(self):
        if self.name not in POLICIES:
            raise ValueError(f"unknown routing policy {self.name}")
        if type(self.kv_event_delay_us) is not int or self.kv_event_delay_us < 0:
            raise ValueError("KV event delay must be a nonnegative integer in microseconds")
        if self.kv_event_delay_us and not POLICIES[self.name].get("prefix"):
            raise ValueError("KV event delay requires a routing policy with a prefix weight")
        if self.affinity_clients and (self.name == "load-only" or self.explain):
            raise ValueError("background affinity requires a scored router without score logs")

    def prepare(self, config: Path, directory: Path, scenario: str) -> str:
        """Retain the reference inputs alongside the actual replay scenario."""
        if self.name == "load-only":
            return scenario
        text = (directory / scenario).read_text(encoding="utf-8")
        models = re.findall(r"^model: +([\w./-]+) *$", text, re.M)
        blocks = re.findall(r"^ +block_size: +([1-9]\d*) *$", text, re.M)
        reference = "endpoint_picker_config: load-only.yaml"
        if len(models) != 1 or len(blocks) != 1 or text.count(reference) != 1:
            raise ValueError("routing requires one model, one block size and the load-only picker")
        template = "prefix-routing.yaml.in"
        shutil.copyfile(config / template, directory / template)
        picker = Template((directory / template).read_text(encoding="utf-8")).substitute(
            model=models[0], block_tokens=blocks[0], **POLICIES[self.name]
        )
        if self.affinity_clients:
            # Keep BLIS's default endpoint selection and enable its experimental
            # session scorer. Only background requests carry a session header.
            flags = (
                "epp_flags: [--endpoint-selector=llm-d.ai/inference-serving=true, "
                "--endpoint-target-ports=8000, --allow-experimental-plugins]"
            )
            text = text.replace(reference, f"{flags}\n  {reference}")
            picker = picker.replace(
                "  - type: max-score-picker",
                "  - type: session-affinity-scorer\n"
                "    parameters: {strategy: session_id}\n  - type: max-score-picker",
            ).replace(
                "      - pluginRef: max-score-picker",
                "      - pluginRef: session-affinity-scorer\n"
                "        weight: 100\n      - pluginRef: max-score-picker",
            )
        (directory / "picker.yaml").write_text(picker, encoding="utf-8")
        (directory / "routed.yaml").write_text(
            text.replace(reference, "endpoint_picker_config: picker.yaml"), encoding="utf-8"
        )
        return "routed.yaml"

    def flags(self) -> list[str]:
        flags = ["--log", "trace"] if self.explain else []
        if self.kv_event_delay_us:
            flags.extend(["--kv-event-delay", str(self.kv_event_delay_us)])
        return flags

    def summary(self, scenario: str) -> dict:
        return {
            "name": self.name,
            "weights": POLICIES[self.name].copy(),
            "kv_event_delay_us": self.kv_event_delay_us,
            "scenario": scenario,
            "explain": self.explain,
            **({"affinity_clients": list(self.affinity_clients)} if self.affinity_clients else {}),
        }


_ADMIT = re.compile(r"\[llm-d\] Request admitted .*?requestID=request_(\d+)")
_ELIGIBLE = re.compile(r"\[llm-d\] Completed running filter plugins .*?remainingEndpoints=(\d+)")
_ACTIVE = re.compile(r"default/instance-(\d+)-rank-0:(\d+)")
_SCORE = re.compile(
    r"\[llm-d\] Calculated score .*?plugin=([\w-]+)/[\w-]+ "
    r"endpoint=default/instance-(\d+)-rank-0 score=([\deE.+-]+)"
)
_KEYS = {
    "active-request-scorer": "active",
    "queue-scorer": "queue",
    "prefix-cache-scorer": "prefix",
}


def explain_routes(
    directory: Path, routing: Routing, rows: list[Result], demand_count: int
) -> None:
    """Extract native scorer observations from the pinned single-profile router's trace.

    Join by request ID, check the selected endpoint against the weighted scores,
    and keep non-deterministic logger fields out of the portable decision log.
    """
    decisions = {}
    eligible = {}
    candidates = None
    with (directory / "blis.log").open(encoding="utf-8") as log:
        for line in log:
            if "[llm-d]" not in line:
                continue
            if m := _ADMIT.search(line):
                request_id = int(m[1])
                if request_id in decisions:
                    raise ValueError("repeated router admission in BLIS trace")
                candidates = decisions[request_id] = {}
            elif candidates is not None and (m := _ELIGIBLE.search(line)):
                eligible[request_id] = int(m[1])
            elif candidates is not None and "[llm-d] Active request counts " in line:
                for worker, count in _ACTIVE.findall(line):
                    candidates[f"instance_{worker}"] = {"in_flight": int(count)}
            elif m := _SCORE.search(line):
                if candidates is None or m[1] not in _KEYS:
                    raise ValueError("unexpected BLIS scorer observation")
                candidate = candidates.setdefault(f"instance_{m[2]}", {})
                key = _KEYS[m[1]]
                if key in candidate:
                    raise ValueError("ambiguous BLIS routing trace")
                candidate[key] = float(m[3])

    weights = POLICIES[routing.name]
    with (directory / "routing.jsonl").open("w", encoding="utf-8") as output:
        for row in sorted(rows, key=lambda r: (r.arrival_us, r.request_id)):
            candidates = decisions.get(row.request_id, {})
            if row.worker and len(candidates) != eligible.get(row.request_id):
                raise ValueError(f"missing eligible worker scores for request {row.request_id}")
            for candidate in candidates.values():
                # The queue scorer can omit a worker until its first metrics sample.
                if "active" not in candidate or ("prefix" in weights and "prefix" not in candidate):
                    raise ValueError(f"incomplete routing trace for request {row.request_id}")
                candidate["score"] = sum(candidate.get(k, 0) * w for k, w in weights.items())
            if row.worker:
                chosen = candidates.get(row.worker)
                if not chosen or any(
                    c["score"] > chosen["score"] + 1e-9 for c in candidates.values()
                ):
                    raise ValueError(
                        f"routing trace disagrees with placement for request {row.request_id}"
                    )
            event = {
                "request_id": row.request_id,
                "arrival_us": row.arrival_us,
                "kind": "demand" if row.request_id < demand_count else "warmup",
                "worker": row.worker,
                "candidates": candidates,
                "status": row.status,
                "local_tokens": row.local_tokens,
                "external_tokens": row.external_tokens,
            }
            print(json.dumps(event, sort_keys=True), file=output)
