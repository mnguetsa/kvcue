"""Run real CPU vLLM and LMCache MP replicas sequentially on an isolated Linux host."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from kvcue.serving.cpu_cache import CHUNK, OUTPUT, SCOPES, options, publish, validate
from kvcue.serving.lmcache import LMCache, LMCacheError
from kvcue.serving.plan import MODEL, REVISION


def checkpoint(name):
    if name == MODEL:
        from huggingface_hub import snapshot_download

        name = snapshot_download(
            name,
            revision=REVISION,
            allow_patterns=["config.json", "generation_config.json", "*.safetensors"],
        )
    path = Path(name).resolve()
    weights = sorted(path.glob("*.safetensors"))
    if not weights or not (path / "config.json").is_file():
        raise RuntimeError("Provide the default model or a local Qwen3 safetensors checkpoint")
    config = json.loads((path / "config.json").read_text())
    if config["model_type"] != "qwen3" or config["vocab_size"] < 128:
        raise RuntimeError("Expected Qwen3 with at least 128 vocabulary entries")
    fingerprints = {}
    for file in [path / "config.json", *weights]:
        with file.open("rb") as stream:
            fingerprints[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return path, fingerprints


def server_command(l2, rpc, http):
    return [
        "lmcache",
        "server",
        "--host",
        "127.0.0.1",
        "--port",
        str(rpc),
        "--http-host",
        "127.0.0.1",
        "--http-port",
        str(http),
        "--transport",
        "zmq",
        "--supported-transfer-mode",
        "lmcache_driven",
        "--l1-size-gb",
        "0.125",
        "--no-l1-use-lazy",
        "--eviction-policy",
        "LRU",
        "--chunk-size",
        str(CHUNK),
        "--l2-adapter",
        json.dumps({"type": "fs", "base_path": str(l2), "shared": True}),
    ]


@contextmanager
def server(l2, env):
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        rpc, http = first.getsockname()[1], second.getsockname()[1]
    process = subprocess.Popen(server_command(l2, rpc, http), env=env)
    try:
        url = f"http://127.0.0.1:{http}"
        deadline = time.monotonic() + 180
        while process.poll() is None:
            try:
                LMCache(url).check()
                break
            except LMCacheError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)
        else:
            raise RuntimeError("LMCache exited during startup")
        yield rpc, url
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def worker(stage, model, dtype, rpc, url, output, revision):
    # Keep vLLM and torch out of the parent. Exiting this process releases
    # its model, engine, SHM handles and local cache before the next stage.
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    if not current_platform.is_cpu():
        raise RuntimeError("This experiment requires a CPU build of vLLM")
    engine = LLM(**options(model, rpc, dtype, revision))
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=OUTPUT, detokenize=False)
    if stage == "source":
        rows = publish(engine, params)
    else:
        cache = LMCache(url, timeout=30, revision=revision)
        cache.check()
        other = LMCache(url, timeout=30, revision="different-revision")
        rows = validate(engine, params, cache, model, other)
    Path(output).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def publication(l2):
    # FS commits completed objects by renaming temporary files to *.data.
    deadline = time.monotonic() + 30
    while True:
        sizes = [p.stat().st_size for p in l2.glob("*.data")]
        if len(sizes) >= len(SCOPES) and min(sizes) > 0:
            return {"objects": len(sizes), "bytes": sum(sizes)}
        if time.monotonic() >= deadline:
            raise RuntimeError("LMCache did not publish all source chunks to filesystem L2")
        time.sleep(0.1)


def run(out, model, dtype):
    if platform.system() != "Linux" or not shutil.which("lmcache"):
        raise RuntimeError("Use Linux with LMCache MP and CPU vLLM installed")
    packages = {p: version(p) for p in ("lmcache", "vllm", "torch", "transformers")}
    for name, expected in (("lmcache", "0.5.8"), ("vllm", "0.35.0")):
        if packages[name].split("+")[0] != expected:
            raise RuntimeError(f"Expected {name} {expected}, found {packages[name]}")
    path, files = checkpoint(model)
    # Identify local weights by content. For a Hub snapshot use its pinned commit.
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    revision = REVISION if model == MODEL else fingerprint
    out.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_TARGET_DEVICE="cpu",
        VLLM_CPU_OMP_THREADS_BIND="nobind",
        OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"),
        PYTHONHASHSEED="0",
        GLOO_SOCKET_IFNAME="lo",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
    )
    report = dict(
        packages=packages,
        machine=platform.machine(),
        dtype=dtype,
        model=MODEL if model == MODEL else "local",
        revision=REVISION if model == MODEL else None,
        cache_revision=revision,
        sha256=files,
        chunk_tokens=CHUNK,
        local_prefix_cache=False,
    )
    with TemporaryDirectory(prefix="kvcue-cpu-") as work:
        # A short local name keeps filesystem keys within the filename limit.
        local = Path(work) / "model"
        local.symlink_to(path, target_is_directory=True)
        l2 = Path(work) / "l2"
        l2.mkdir()
        for stage in ("source", "target"):
            print(f"Starting CPU {stage}", flush=True)
            with server(l2, env) as (rpc, url):
                result = out / f"{stage}.json"
                job = [stage, str(local), dtype, rpc, url, str(result), revision]
                subprocess.run(
                    [sys.executable, __file__, "_worker"],
                    env=env,
                    input=json.dumps(job),
                    text=True,
                    timeout=600,
                    check=True,
                )
                report[stage] = json.loads(result.read_text())
                if stage == "source":
                    report["shared_l2"] = publication(l2)
    report["passed"] = True
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"CPU cache validation passed. Results saved to {out.resolve() / 'report.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=MODEL, help="Local Qwen3 directory or pinned default")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    run(args.out, args.model, args.dtype)


if __name__ == "__main__":
    if sys.argv[1:] == ["_worker"]:
        worker(*json.load(sys.stdin))
    else:
        main()
