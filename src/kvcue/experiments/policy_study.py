"""Paired experiments with shared writes, equal speculative budgets and demand reads."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_policy import POLICY_VERSION
from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import DEVICES, SharedConfig
from kvcue.experiments.paired import environment
from kvcue.experiments.prefix_study import (
    HOST_MIB,
    LIMITS,
    calibration,
    policy_trace,
    prefill_cost,
    prepare_scenario,
    settings,
)
from kvcue.experiments.prefix_workload import PROFILES, workload
from kvcue.experiments.runner import run
from kvcue.gateway.io_policy import IOPolicy


@dataclass(frozen=True)
class Arm:
    name: str
    signal: str = "none"
    filtered: bool = True
    capped: bool = False
    demand: str = "fetch"


@dataclass(frozen=True)
class PolicyPlan:
    tokens: int = 1024
    spacing: int = 6
    device: str = "nvme_gen4"
    profile: str = "mixed"
    requests: int = 400
    seeds: tuple[int, ...] = (42,)
    shared_mib: int = 8192
    rate_mib_s: int = 256
    burst_mib: int = 320
    demand_only: bool = False
    projected: bool = False

    def __post_init__(self):
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or not all(0 <= s < 2**63 for s in self.seeds)
        ):
            raise ValueError("specify each seed once in the supported range")
        if self.device not in DEVICES or self.profile not in PROFILES:
            raise ValueError("unknown device or profile")
        if self.tokens % 16 or not 16 <= self.tokens <= 2048:
            raise ValueError("use 16–2048 tokens in whole blocks of 16")
        if min(self.requests, self.spacing, self.shared_mib, self.rate_mib_s, self.burst_mib) <= 0:
            raise ValueError("request count, spacing, capacity and budgets must be positive")

    def arms(self) -> list[Arm]:
        arms = [Arm("local", filtered=False)]
        for filtered, prefix in [(False, "raw-"), (True, "")]:
            arms.append(Arm(prefix + "shared", filtered=filtered))
            if not self.demand_only:
                for source in ("client", "server"):
                    arms.append(Arm(prefix + source + "-open", source, filtered))
                    arms.append(Arm(prefix + source, source, filtered, True))
        modes = ["adaptive", "recompute"]
        if self.projected:
            modes.append("projected")
        for mode in modes:
            for name in ("shared",) if self.demand_only else ("shared", "client", "server"):
                signal = name if name != "shared" else "none"
                arms.append(Arm(name + "-" + mode, signal, True, signal != "none", mode))
        return arms

    def policy(self, arm: Arm, cost: int) -> IOPolicy | None:
        if arm.name == "local":
            return None
        return IOPolicy(
            arm.filtered, arm.demand, cost, self.rate_mib_s if arm.capped else None, self.burst_mib
        )

    def inputs(self, seed: int):
        return workload(seed, self.requests, self.tokens, self.spacing, self.profile)

    def manifest(self, version: str = POLICY_VERSION):
        fixed = settings()
        del fixed["policies"]
        return {**fixed, "io_version": version, "arms": [asdict(a) for a in self.arms()]}


def execute(root: Path, plan: PolicyPlan, jobs: int = 1):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    binary = Path(os.getenv("KVCUE_BLIS_POLICY", ".tools/blis-policy"))
    if not binary.is_file():
        raise ValueError("Policy BLIS missing. Run 'make setup-policy'.")
    root.mkdir(parents=True, exist_ok=False)
    config = prepare_scenario(root)
    manifest = {**plan.manifest(), "plan": asdict(plan), "environment": environment()}
    (root / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    run(
        calibration(plan.tokens),
        BlisBackend(binary, config, 1),
        root / "calibration" / str(plan.tokens),
    )
    cost = prefill_cost(root, plan.tokens)
    shared = SharedConfig(plan.shared_mib, HOST_MIB, plan.device)

    def simulate(seed, trace, arm):
        has_signal = arm.signal != "none"
        backend = BlisBackend(
            binary,
            config,
            2,
            shared if arm.name != "local" else None,
            routing=Routing("cache-aware"),
            prefetch=has_signal,
            preparation="transfer" if has_signal else "warmup",
            limits=LIMITS,
            server_predictions=arm.signal == "server",
            io_policy=plan.policy(arm, cost),
        )
        path = root / f"seed-{seed}" / arm.name
        summary = run(policy_trace(trace, arm.signal), backend, path)
        if summary["metrics"]["completed"] != plan.requests:
            raise ValueError(f"{path} lost demand. Inspect outcomes before comparing latency.")

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for seed in plan.seeds:
            trace = plan.inputs(seed)
            futures = [pool.submit(simulate, seed, trace, a) for a in plan.arms()]
            for future in futures:
                future.result()
            print(f"Finished {root}/seed-{seed}", flush=True)
