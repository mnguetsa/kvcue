"""Run matched serving arms from separate cold starts on an approved GPU host."""

import argparse
import contextlib
import hashlib
import io
import json
import random
import signal
import subprocess
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import runtime
import stack

from kvcue.experiments.paired import environment
from kvcue.serving.plan import ARMS, CACHE_MODEL, CHUNK, MODEL, REVISION, SCENARIOS, Plan, schedule
from kvcue.serving.report import read, summarize
from kvcue.serving.run import execute, write


def source_digest():
    """Identify uncommitted and exported experiment code even without Git metadata."""
    digest = hashlib.sha256()
    files = [
        *Path("scripts/serving").glob("*.py"),
        *Path("src/kvcue/serving").glob("*.py"),
        Path("src/kvcue/contracts.py"),
        Path("src/kvcue/gateway/io_policy.py"),
        *(
            Path(f"src/kvcue/experiments/{part}.py")
            for part in ("prefix_workload", "metrics", "workload", "paired", "reporting")
        ),
    ]
    for path in sorted(files):
        digest.update(path.as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def run(root, plan, seeds, scenarios, plan_only):
    if not seeds or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**63 for s in seeds):
        raise ValueError("use distinct nonnegative 63-bit seeds")
    if len(set(scenarios)) != len(scenarios):
        raise ValueError("choose each scenario once")
    pins = (runtime.MODEL, runtime.CACHE_MODEL, runtime.REVISION, runtime.CHUNK)
    if pins != (MODEL, CACHE_MODEL, REVISION, CHUNK):
        raise ValueError("serving runtime differs from the study")
    root.mkdir(exist_ok=False, parents=True)
    order = []
    for scenario in scenarios:
        for seed in seeds:
            trace = schedule(plan, seed, scenario)
            folder = root / scenario / str(seed)
            folder.mkdir(parents=True)
            write(folder / "schedule.json", trace)
            arms = list(ARMS)
            random.Random(f"order/{scenario}/{seed}").shuffle(arms)
            order.extend((scenario, seed, arm) for arm in arms)
    manifest = dict(
        schema=1,
        mode="plan" if plan_only else "serving",
        created=datetime.now(UTC).isoformat(),
        environment=environment(),
        source_sha256=source_digest(),
        image=stack.IMAGE,
        packages=runtime.VERSIONS,
        model=MODEL,
        cache_model=CACHE_MODEL,
        revision=REVISION,
        settings=asdict(plan),
        seeds=seeds,
        scenarios=scenarios,
        order=order,
    )
    write(root / "study.json", manifest)
    print(
        f"Planned {len(order)} fresh stacks × {plan.requests} foreground requests in {root}",
        flush=True,
    )
    if plan_only:
        print("Plan only. No services started or measurements recorded.")
        return

    stage = "preflight"
    try:
        stack.host()
        hardware = io.StringIO()
        with contextlib.redirect_stdout(hardware):
            stack.check()
        host = json.loads(hardware.getvalue())
        write(root / "host.json", host)
        for scenario, seed, arm in order:
            stage = f"{scenario}/{seed}/{arm}"
            print(f"Starting {stage}", flush=True)
            folder = root / scenario / str(seed)
            trace = read(folder / "schedule.json")
            if source_digest() != manifest["source_sha256"]:
                raise RuntimeError("experiment source changed between runs")
            if trace != schedule(plan, seed, scenario):
                raise ValueError("schedule changed during study")
            container = stack.start("local" if arm == "local" else "shared")
            try:
                image = stack.command("docker", "inspect", "--format", "{{.Image}}", container)
                if image != host["id"]:
                    raise RuntimeError("image changed between runs")
                failures = execute(folder / arm, trace, arm)
                print(f"{stage} ended with {failures} request errors", flush=True)
            finally:
                stack.stop(container)
        stage = "report"
        print(summarize(root))
        write(root / "status.json", {"stage": stage, "state": "complete"})
    except BaseException as exc:
        write(root / "status.json", dict(stage=stage, state="incomplete", error=type(exc).__name__))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help="new study directory under runs/")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--requests", type=int, help="override foreground request count per arm")
    parser.add_argument("--seeds", type=int, nargs="+", help="default 67")
    parser.add_argument("--scenarios", choices=SCENARIOS, nargs="+", help="default both")
    parser.add_argument("--plan-only", action="store_true", help="save traces without using Docker")
    parser.add_argument("--summarize", type=Path, help="recheck all saved arms offline, pass alone")
    opts = vars(parser.parse_args())
    try:
        if "summarize" in opts:
            if len(opts) != 1:
                parser.error("--summarize must be used alone")
            print(summarize(opts["summarize"]))
            return
        dry = opts.get("plan_only", False)
        plan = Plan(**read(opts.get("config", Path("configs/serving/paired.json"))))
        if "requests" in opts:
            plan = replace(plan, requests=opts["requests"])
        root = opts.get("out", Path("runs/serving-plan" if dry else "runs/serving-study"))
        run(root, plan, opts.get("seeds", [67]), opts.get("scenarios", SCENARIOS), dry)
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    main()
