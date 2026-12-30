"""Matched, cold BLIS replays for the prefix-length and client-signal studies."""

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import SharedConfig
from kvcue.adapters.blis_transfer import TRANSFER_VERSION
from kvcue.contracts import Request, Trace
from kvcue.experiments.paired import TTFT_TARGET_MS, environment
from kvcue.experiments.prefix_workload import CLIENTS, LEAD_MS, PROFILES, predict, workload
from kvcue.experiments.runner import run
from kvcue.gateway.signals import Limits
from kvcue.report import load_report

POLICIES = ("local", "shared", "direct", "adaptive", "server", "cost")
LIMITS = Limits(prefix_tokens=4096)
HOST_MIB = 512
WINDOW = 2304
BLOCK = 16


@dataclass(frozen=True)
class PrefixPlan:
    seeds: tuple[int, ...] = (42,)
    lengths: tuple[int, ...] = (256, 512, 1024, 2048)
    spacings: tuple[int, ...] = (1, 6)
    profiles: tuple[str, ...] = ("mixed",)
    requests: int = 400
    shared_mib: int = 8192

    def __post_init__(self):
        for values in (self.seeds, self.lengths, self.spacings, self.profiles):
            if not values or len(set(values)) != len(values):
                raise ValueError("specify each seed, length, spacing and profile once")
        if any(not 0 <= s < 2**63 for s in self.seeds) or not set(self.profiles) <= set(PROFILES):
            raise ValueError("invalid seed or profile")
        if min(self.requests, self.shared_mib, *self.spacings) <= 0:
            raise ValueError("requests, capacity and spacing must be positive")
        if any(t % BLOCK or not BLOCK <= t <= 2048 for t in self.lengths):
            raise ValueError("prefixes must be multiples of 16 between 16 and 2048")

    def cases(self):
        return product(self.profiles, self.spacings, self.lengths)


def settings():
    return dict(
        version=1,
        transfer_version=TRANSFER_VERSION,
        clients=CLIENTS,
        workers=2,
        host_mib=HOST_MIB,
        limits=asdict(LIMITS),
        lead_ms=LEAD_MS,
        ttft_target_ms=TTFT_TARGET_MS,
        model_window=WINDOW,
        policies=list(POLICIES),
    )


def case_path(seed: int, profile: str, spacing: int, tokens: int) -> Path:
    return Path(f"seed-{seed}", f"{profile}-{spacing}x", f"{tokens}tok")


def prepare_scenario(root: Path) -> Path:
    source = Path("configs/blis")
    config = root / "config"
    config.mkdir()
    for name in ("load-only.yaml", "prefix-routing.yaml.in"):
        shutil.copyfile(source / name, config / name)
    scenario = (source / "scenario.yaml").read_text(encoding="utf-8")
    if scenario.count("max_model_len: 1024") != 1 or "block_size: 16" not in scenario:
        raise ValueError("expected the original 1024-token scenario with 16-token blocks")
    (config / "scenario.yaml").write_text(
        scenario.replace("max_model_len: 1024", f"max_model_len: {WINDOW}"), encoding="utf-8"
    )
    return config


def calibration(tokens: int) -> Trace:
    # Same prefix and suffix length, idle replica. Only the second request has local KV.
    return Trace(0, tuple(Request(t, 0, tokens, 32, 8) for t in (1000, 2_001_000)))


def prefill_cost(root: Path, tokens: int) -> int:
    report = load_report(root / "calibration" / str(tokens))
    first, second = report.rows
    if (
        report.trace != calibration(tokens)
        or report.metrics["completed"] != 2
        or first.local_tokens
        or second.local_tokens != tokens
        or first.arrival_us + first.e2e_us >= second.arrival_us
    ):
        raise ValueError(f"invalid cold and warm calibration for {tokens} tokens")
    return max(0, first.ttft_us - second.ttft_us) // (tokens // BLOCK)


def policy_trace(trace: Trace, policy: str) -> Trace:
    if policy == "server":
        return replace(trace, hints=predict(trace.requests))
    return trace


def execute(root: Path, plan: PrefixPlan, jobs: int = 1) -> None:
    binary = Path(os.getenv("KVCUE_BLIS_TRANSFER", ".tools/blis-transfer"))
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if not binary.is_file():
        raise ValueError("Transfer BLIS missing. Run 'make setup-transfer'.")
    root.mkdir(parents=True, exist_ok=False)
    config = prepare_scenario(root)
    manifest = {**settings(), "plan": asdict(plan), "environment": environment()}
    (root / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    estimates = {}
    for tokens in plan.lengths:
        run(calibration(tokens), BlisBackend(binary, config, 1), root / "calibration" / str(tokens))
        estimates[tokens] = prefill_cost(root, tokens)

    def simulate(trace: Trace, directory: Path, policy: str) -> None:
        cost = estimates[trace.requests[0].prefix_tokens] if policy == "cost" else None
        backend = BlisBackend(
            binary,
            config,
            2,
            None if policy == "local" else SharedConfig(plan.shared_mib, HOST_MIB),
            routing=Routing("cache-aware"),
            prefetch=policy not in ("local", "shared"),
            preparation={"local": "warmup", "shared": "warmup", "adaptive": "adaptive"}.get(
                policy, "transfer"
            ),
            expected_lead_ms=LEAD_MS,
            limits=LIMITS,
            recompute_us_per_block=cost,
            server_predictions=policy == "server",
        )
        path = root / directory / policy
        summary = run(policy_trace(trace, policy), backend, path)
        if summary["metrics"]["completed"] != plan.requests:
            raise ValueError(f"{path} lost demand. Inspect outcomes before comparing latency.")

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for seed in plan.seeds:
            for profile, spacing, tokens in plan.cases():
                trace = workload(seed, plan.requests, tokens, spacing, profile)
                folder = case_path(seed, profile, spacing, tokens)
                futures = [pool.submit(simulate, trace, folder, p) for p in POLICIES]
                for future in futures:
                    future.result()
                print(f"Finished {folder}", flush=True)
