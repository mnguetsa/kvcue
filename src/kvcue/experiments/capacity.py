"""Paired BLIS experiments varying only the shared store budget within each policy."""

import json
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import SharedConfig
from kvcue.contracts import Trace
from kvcue.experiments.paired import TTFT_TARGET_MS, environment
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate_clients

CLIENTS = 8
WORKERS = 2
LEAD_MS = 100


@dataclass(frozen=True)
class Variant:
    name: str
    routing: str = "load-only"
    preparation: str = "off"
    control: str | None = None


LOCAL = (
    Variant("A"),
    Variant("A+routing", "cache-aware"),
    Variant("C", "load-only", "warmup", "A"),
)
SHARED = (
    Variant("B"),
    Variant("B+hints", "load-only", "warmup", "B"),
    Variant("B+routing", "cache-aware"),
    Variant("D1", "cache-aware", "warmup", "B+routing"),
    Variant("D2", "cache-aware", "transfer", "B+routing"),
    Variant("D3", "cache-aware", "adaptive", "B+routing"),
)


@dataclass(frozen=True)
class Plan:
    seeds: tuple[int, ...] = (42,)
    capacities_mib: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
    requests: int = 1000

    def __post_init__(self):
        if not self.seeds or any(not 0 <= s < 2**63 for s in self.seeds):
            raise ValueError("expected seeds in [0, 2**63)")
        if not self.capacities_mib or min(self.capacities_mib) < 1 or self.requests < 1:
            raise ValueError("capacities and requests must be positive")
        for values in (self.seeds, self.capacities_mib):
            if len(set(values)) != len(values):
                raise ValueError("pass each seed and capacity once")

    def cases(self) -> Iterator[tuple[int, Variant]]:
        # Zero is a label for disabled storage. No zero-sized tier is provisioned.
        for variant in LOCAL:
            yield 0, variant
        for mib in sorted(self.capacities_mib):
            for variant in SHARED:
                yield mib, variant

    @classmethod
    def load(cls, root: Path) -> "Plan":
        saved = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        if any(saved.get(k) != v for k, v in _settings().items()):
            raise ValueError("incompatible capacity study plan")
        return cls(tuple(saved["seeds"]), tuple(saved["capacities_mib"]), saved["requests"])


def folder(seed: int, mib: int, name: str) -> Path:
    return Path(f"seed-{seed}", f"{mib}MiB" if mib else "local", name)


def _settings() -> dict:
    return {
        "version": 1,
        "clients": CLIENTS,
        "workers": WORKERS,
        "lead_ms": LEAD_MS,
        "ttft_target_ms": TTFT_TARGET_MS,
        "local": [asdict(v) for v in LOCAL],
        "shared": [asdict(v) for v in SHARED],
    }


def execute(root: Path, plan: Plan, jobs: int = 1) -> None:
    binary = Path(os.getenv("KVCUE_BLIS_TRANSFER", ".tools/blis-transfer"))
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if not binary.is_file():
        raise ValueError("Transfer BLIS missing. Run 'make setup-transfer'.")
    root.mkdir(parents=True, exist_ok=False)
    manifest = {**_settings(), **asdict(plan), **environment()}
    (root / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    def replay(trace: Trace, case: tuple[int, Variant]) -> None:
        mib, variant = case
        backend = BlisBackend(
            binary,
            Path("configs/blis"),
            WORKERS,
            SharedConfig(shared_mib=mib) if mib else None,
            prefetch=variant.preparation != "off",
            routing=Routing(variant.routing),
            preparation=variant.preparation if variant.preparation != "off" else "warmup",
            expected_lead_ms=LEAD_MS,
        )
        path = root / folder(trace.seed, mib, variant.name)
        summary = run(trace, backend, path)
        if summary["metrics"]["completed"] != plan.requests:
            raise ValueError(f"{path} lost demand")

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for seed in plan.seeds:
            trace = generate_clients(seed, plan.requests, CLIENTS, LEAD_MS)
            futures = [pool.submit(replay, trace, case) for case in plan.cases()]
            for future in futures:
                future.result()
            print(f"Finished seed {seed} in {root}", flush=True)
