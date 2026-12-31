"""Launch NVIDIA Dynamo on CPU and compare two live Mocker routing modes."""

import argparse
import hashlib
import os
import random
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from http.client import HTTPException
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from kvcue.experiments.paired import environment
from kvcue.serving.dynamo import Dynamo
from kvcue.serving.metrics import snapshot
from kvcue.serving.mocker import MODES, measure, report
from kvcue.serving.plan import KV_BYTES_PER_TOKEN, MODEL, REVISION, SCENARIOS, Plan, schedule
from kvcue.serving.run import write

RELEASE = "1.8.0"
URL = "http://127.0.0.1:8100"
PORTS = (8190, 8191)
FILES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
ENGINE = [
    "--engine-type",
    "vllm",
    "--block-size",
    "16",
    "--max-model-len",
    "8192",
    "--num-gpu-blocks-override",
    "4096",
    "--max-num-seqs",
    "8",
    "--kv-bytes-per-token",
    str(KV_BYTES_PER_TOKEN),
    "--enable-prefix-caching",
]


def requirements():
    versions = {name: version(name) for name in ("ai-dynamo", "ai-dynamo-runtime")}
    if any(v != RELEASE for v in versions.values()):
        raise RuntimeError(f"Expected ai-dynamo and ai-dynamo-runtime {RELEASE}")
    for package in ("aisim", "pydantic", "transformers"):
        versions[package] = version(package)
    default = Path(".tools/hf/models--Qwen--Qwen3-0.6B/snapshots") / REVISION
    path = Path(os.environ.get("KVCUE_MOCKER_MODEL", default)).resolve()
    for name, digest in FILES.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unexpected {name} for the pinned model revision")
    return path, versions


def metrics():
    return snapshot(PORTS, ())


def commands(model, mode):
    common = ["--discovery-backend", "file"]
    frontend = [
        sys.executable,
        "-m",
        "dynamo.frontend",
        *common,
        "--http-host",
        "127.0.0.1",
        "--http-port",
        "8100",
        "--router-mode",
        mode,
        "--router-min-initial-workers",
        "2",
    ]
    worker = [
        sys.executable,
        "-m",
        "dynamo.mocker",
        *common,
        "--model-path",
        str(model),
        "--model-name",
        MODEL,
        *ENGINE,
    ]
    return [(frontend, {}), *((worker, {"DYN_SYSTEM_PORT": str(p)}) for p in PORTS)]


@contextmanager
def services(model, mode):
    with TemporaryDirectory(prefix="kvcue-mocker-") as directory:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DYN_", "HF_"))}
        env.update(
            PYTHONHASHSEED="0",
            DYN_FILE_KV=str(Path(directory) / "registry"),
            DYN_TCP_RPC_HOST="127.0.0.1",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            RAYON_NUM_THREADS="2",
            TOKIO_WORKER_THREADS="2",
        )
        processes = []
        try:
            for args, extra in commands(model, mode):
                processes.append(subprocess.Popen(args, env={**env, **extra}))
            frontend = Dynamo(URL)
            until = time.monotonic() + 120
            last = None
            while time.monotonic() < until:
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("Dynamo process exited during startup")
                try:
                    frontend.check(MODEL)
                    metrics()
                    break
                except (OSError, RuntimeError, HTTPException) as exc:
                    last = exc
                time.sleep(0.5)
            else:
                raise RuntimeError(f"Dynamo readiness timeout. Last check {last}")
            yield frontend
        finally:
            for proc in reversed(processes):
                if proc.poll() is None:
                    proc.terminate()
            until = time.monotonic() + 5
            for proc in processes:
                try:
                    proc.wait(timeout=max(0, until - time.monotonic()))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def study(out, seeds, requests):
    if len(set(seeds)) != len(seeds) or not all(0 <= n < 2**63 for n in seeds):
        raise ValueError("Use unique nonnegative 63-bit seeds")
    model, versions = requirements()
    plan = Plan(requests=requests)
    out.mkdir(exist_ok=False, parents=True)
    write(
        out / "manifest.json",
        dict(
            schema=1,
            mode="dynamo-mocker",
            environment=environment(),
            packages=versions,
            model=MODEL,
            revision=REVISION,
            files=FILES,
            worker_options=ENGINE,
            modes=MODES,
            scenarios=SCENARIOS,
            seeds=seeds,
            plan=asdict(plan),
        ),
    )
    results = []
    stage = "setup"
    try:
        for scenario in SCENARIOS:
            for seed in seeds:
                trace = schedule(plan, seed, scenario)
                folder = out / scenario / str(seed)
                folder.mkdir(parents=True)
                write(folder / "schedule.json", trace)
                order = list(MODES)
                random.Random(f"mocker/{seed}/{scenario}").shuffle(order)
                for mode in order:
                    stage = f"{scenario}/{seed}/{mode}"
                    print(f"Starting {stage}", flush=True)
                    path = folder / mode
                    path.mkdir()
                    with services(model, mode) as frontend:
                        row = measure(path, trace, frontend, metrics)
                    results.append(dict(scenario=scenario, seed=seed, mode=mode, **row))
                    write(out / "results.json", results)
        failures = sum(row["errors"] + row["pressure_errors"] for row in results)
        text = report(results)
        (out / "report.md").write_text(text, encoding="utf-8")
        print(text)
        if failures:
            raise RuntimeError(f"Observed {failures} failed requests. Check observations.json")
    except BaseException as exc:
        write(out / "status.json", dict(state="incomplete", stage=stage, error=type(exc).__name__))
        raise
    write(out / "status.json", dict(state="complete"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/mocker"))
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[67])
    try:
        study(**vars(parser.parse_args()))
    except (OSError, RuntimeError, ValueError, PackageNotFoundError, HTTPException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    main()
