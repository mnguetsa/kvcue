"""Replay matched traffic offline using AISim's engine or Dynamo's KV router."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from kvcue.experiments.paired import environment
from kvcue.serving.dynosim import (
    BACKEND,
    HARDWARE,
    REPLICAS,
    VERSION,
    comparisons,
    identify_dynamo,
    prediction,
    summarize,
    verify_control,
    workload,
)
from kvcue.serving.plan import MODEL, REVISION, SCENARIOS, Plan, schedule


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)


def replay(config, stack):
    # Keep the optional simulator out of ordinary KVCue installations.
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.replay import ReplayOutputRequirements
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk.hf_model_files import ModelFileCache

    engine = config["engine"]
    if "ais_perf_model" in engine:
        if ModelFileCache().pinned(MODEL, "main") != REVISION:
            raise ValueError(
                f"expected cached metadata for {MODEL} at {REVISION}, see docs/serving/dynosim.md"
            )
        # Use the pinned wheel's hardware descriptions without downloading silicon tables.
        engine["ais_perf_model"][0]["systems_paths"] = [str(PACKAGED_SYSTEMS_DIR)]
    adapters = {}
    if stack == "dynamo":
        from aisim.sweeper.provider import AdapterReplaySpec, RuntimeHookSpec
        from dynamo.replay.simulation import DynamoReplayRunnerFactory

        # Dynamo 1.8's placement hook. An omitted hook silently selects round robin.
        hook = RuntimeHookSpec(
            provider="dynamo.router",
            kind="placement_policy",
            api_version=1,
            config={"router_mode": "kv_router", "router_config": {}},
        )
        adapters["dynamo.router"] = AdapterReplaySpec(runtime_hooks=(hook,))
        factory = DynamoReplayRunnerFactory()
    else:
        factory = EngineReplayRunnerFactory()
    spec = prediction_to_replay_spec(
        CorePredictionConfig.model_validate(config), adapter_specs=adapters
    )
    factory.capabilities().require_compatible(spec)
    runner = factory.create(worker_id=0)
    try:
        report = runner.run(
            spec,
            output_requirements=ReplayOutputRequirements(
                include_raw_report=True, capture_per_request=True
            ),
        )
        native = report.metadata["native_report"]
        if stack == "dynamo":
            return dict(
                **native["summary"], per_request=native["per_request"], coverage=native["coverage"]
            )
        return native
    finally:
        runner.close()


def verify_timing(provenance, timing):
    actual = provenance["aggregated"]
    required = (
        dict(estimator="fixed", timing_source="configured")
        if timing == "fixed"
        else dict(
            estimator="op_level", timing_source="aic", database_mode="SOL", data_version=BACKEND
        )
    )
    if any(actual.get(k) != v for k, v in required.items()):
        raise ValueError("unexpected AISim timing provenance")


def report_text(results, pairs, timing, stack):
    description = (
        "Analytical speed-of-light timing. Values are idealized estimates."
        if timing == "sol"
        else "Fixed 15 ms prefill and 2 ms decode per pass. No hardware prediction."
    )
    router = "Dynamo KV-aware" if stack == "dynamo" else "Round-robin"
    evidence = (
        "Dynamo omits timing provenance. Single-worker TTFT and reuse matched an AISim control."
        if stack == "dynamo"
        else "AISim returned timing provenance for every configuration."
    )
    lines = [
        "# Offline AISim scale comparison",
        "",
        f"{description} {router} routing with local KV only.",
        evidence,
        "No LMCache, client hints or measurements from physical GPUs.",
        "",
        "Only foreground demand contributes to the table. The busy-owner schedule",
        "adds background traffic across replicas without pinning a specific owner.",
        "",
        "| Schedule | Seed | Profile | Workers | Demand | p50 ms | p95 ms | p99 ms |"
        " Local reuse | Demand/s |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        t = row["ttft_ms"]
        lines.append(
            f"| {row['scenario']} | {row['seed']} | {row['hardware']} | {row['workers']} |"
            f" {row['completed']} | {t['p50']:.4f} | {t['p95']:.4f} | {t['p99']:.4f} |"
            f" {row['local_reuse_pct']:.2f}% | {row['demand_rps']:.2f} |"
        )
    lines += [
        "",
        "## Paired change in p95 TTFT",
        "",
        "Median of candidate minus baseline across matching seeds. Negative is faster.",
        "",
        "| Schedule | Candidate | Baseline | Change (ms) |",
        "|---|---|---|---:|",
    ]
    for pair in pairs:
        lines.append(
            f"| {pair['scenario']} | {pair['candidate']} | {pair['baseline']} |"
            f" {pair['median_delta_ms']:+.4f} |"
        )
    if stack == "dynamo":
        lines += [
            "",
            "## Single-worker end-to-end latency",
            "",
            "Dynamo minus AISim engine across foreground requests. Decode timing can differ",
            "even on one worker. Comparisons across stacks combine runtime and routing effects.",
            "",
            "| Schedule | Seed | Profile | Min (ms) | Median (ms) | Max (ms) |",
            "|---|---:|---|---:|---:|---:|",
        ]
        for row in results:
            if row["workers"] == 1:
                c = row["engine_control"]
                lines.append(
                    f"| {row['scenario']} | {row['seed']} | {row['hardware']} |"
                    f" {c['min_e2e_delta_ms']:+.4f} | {c['median_e2e_delta_ms']:+.4f} |"
                    f" {c['max_e2e_delta_ms']:+.4f} |"
                )
    return "\n".join(lines) + "\n"


def run(root, plan, seeds, timing, stack="engine"):
    if not seeds or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**63 for s in seeds):
        raise ValueError("use distinct nonnegative 63-bit seeds")
    if version("aisim") != VERSION:
        raise ValueError(f"install aisim=={VERSION} in an isolated environment")
    extra = {}
    if stack == "dynamo":
        extra = {name: version(name) for name in ("ai-dynamo", "ai-dynamo-runtime")}
        if any(v.partition("+")[0] != "1.8.0" for v in extra.values()):
            raise ValueError("use ai-dynamo and ai-dynamo-runtime 1.8.0")
    root.mkdir(exist_ok=False, parents=True)
    # A configured fixed pass has no GPU identity. Use just one placeholder spec.
    profiles = HARDWARE if timing == "sol" else ("fixed",)
    write(
        root / "study.json",
        dict(
            schema=1,
            mode=f"offline-{stack}",
            router="kv_router" if stack == "dynamo" else "round_robin",
            session_id_source="ordinal_uuid" if stack == "dynamo" else "native",
            packages=extra,
            aisim=VERSION,
            vllm=BACKEND,
            timing=timing,
            model=MODEL,
            revision=REVISION if timing == "sol" else None,
            hardware=profiles,
            workers=REPLICAS,
            settings=asdict(plan),
            seeds=seeds,
            scenarios=SCENARIOS,
            environment=environment(),
        ),
    )
    results = []
    for scenario in SCENARIOS:
        for seed in seeds:
            folder = root / scenario / str(seed)
            folder.mkdir(parents=True)
            trace = schedule(plan, seed, scenario)
            write(folder / "schedule.json", trace)
            rows = workload(trace)
            path = folder / "mooncake.jsonl"
            jsonl(path, rows)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            for hw in profiles:
                for n in REPLICAS:
                    cell = folder / f"{hw}-{n}"
                    cell.mkdir()
                    config = prediction(hw if timing == "sol" else HARDWARE[0], n, timing, path)
                    write(cell / "config.json", config)
                    native = replay(config, stack)
                    if stack == "dynamo":
                        identify_dynamo(native, rows)
                    else:
                        verify_timing(native["prediction_provenance"], timing)
                    metrics = summarize(native, rows, n, plan)
                    if stack == "dynamo" and n == 1:
                        # Dynamo 1.8 omits the native engine's timing provenance.
                        # Cross-check every workload and hardware profile before scaling out.
                        control = replay(config, "engine")
                        verify_timing(control["prediction_provenance"], timing)
                        summarize(control, rows, n, plan)
                        metrics["engine_control"] = verify_control(native, control)
                        write(cell / "engine-control.json", control)
                    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                        raise ValueError("trace changed during replay")
                    jsonl(cell / "requests.jsonl", native.pop("per_request"))
                    write(cell / "prediction.json", native)
                    results.append(
                        dict(
                            scenario=scenario,
                            seed=seed,
                            hardware=hw,
                            workers=n,
                            trace_sha256=digest,
                            **metrics,
                        )
                    )
    pairs = comparisons(results)
    write(
        root / "summary.json", dict(stack=stack, timing=timing, results=results, comparisons=pairs)
    )
    report = report_text(results, pairs, timing, stack)
    (root / "report.md").write_text(report, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/dynosim"))
    parser.add_argument("--requests", type=int, default=Plan.requests)
    parser.add_argument("--seeds", type=int, nargs="+", default=[67])
    parser.add_argument("--timing", choices=("sol", "fixed"), default="sol")
    parser.add_argument("--stack", choices=("engine", "dynamo"), default="engine")
    args = parser.parse_args()
    os.environ["AISIM_DATA_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        print(run(args.out, Plan(requests=args.requests), args.seeds, args.timing, args.stack))
        print(f"Saved {args.out / 'report.md'}")
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
