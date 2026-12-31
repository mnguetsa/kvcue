"""Control a single, temporary KVCue stack on a dedicated Linux GPU host."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path

import runtime

IMAGE = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0"
NAME = "kvcue-serving"
LABEL = "org.kvcue.experiment=serving-v1"
HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / ".tools/serving-hub"


def command(*args, timeout=15):
    return subprocess.check_output(args, timeout=timeout, text=True).strip()


def host():
    if platform.system() != "Linux" or not shutil.which("docker"):
        raise RuntimeError("Requires a Linux host with Docker and two NVIDIA GPUs")
    # Keep the host mounts, port checks and lifecycle on the same local daemon.
    endpoint = os.environ.get("DOCKER_HOST") or command(
        "docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"
    )
    if not endpoint.startswith("unix://") or os.environ.get("DOCKER_CONTEXT"):
        raise RuntimeError("Use a local Docker socket and unset DOCKER_CONTEXT")


def check():
    engine = command("docker", "info", "--format", "{{.ServerVersion}}")
    if int(engine.split(".")[0]) < 28:
        raise RuntimeError("Use Docker 28+ for loopback port isolation")
    gpus = command("nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader")
    if not {"0", "1"} <= {row.split(",")[0] for row in gpus.splitlines()}:
        raise RuntimeError("Two dedicated GPUs at indices 0 and 1 are required")
    model = CACHE / ("models--" + runtime.MODEL.replace("/", "--"))
    snapshot = model / "snapshots" / runtime.REVISION
    if not all((snapshot / f).is_file() for f in runtime.FILES):
        raise RuntimeError("Missing model files. Run stack.py prepare")
    if (model / "refs/main").read_text().strip() != runtime.REVISION:
        raise RuntimeError("Unexpected model revision. Run stack.py prepare")
    with (snapshot / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != runtime.WEIGHTS_SHA256:
            raise RuntimeError("Unexpected weights checksum")
    image_id = command("docker", "image", "inspect", "--format", "{{.Id}}", IMAGE)
    print(json.dumps({"image": IMAGE, "id": image_id, "docker": engine, "gpus": gpus.splitlines()}))
    return image_id


def base(preparing):
    access = "" if preparing else ",readonly"
    return [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--init",
        "--mount",
        f"type=bind,src={HERE / 'runtime.py'},dst=/kvcue.py,readonly",
        "--mount",
        f"type=bind,src={CACHE},dst={runtime.HUB}{access}",
        "--entrypoint",
        "python3",
        "-e",
        "HF_HOME=/tmp/kvcue-hf",
        "-e",
        f"HF_HUB_CACHE={runtime.HUB}",
        "-e",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
        "-e",
        "HF_HUB_DISABLE_TELEMETRY=1",
    ]


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "pull", IMAGE], check=True)
    subprocess.run(
        [
            *base(True),
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "HOME=/tmp",
            "-e",
            "HF_HUB_DISABLE_XET=1",
            IMAGE,
            "/kvcue.py",
            "prepare",
        ],
        check=True,
    )


def launch(mode, image_id):
    ports = [8000, 8090, 8091]
    args = [
        *base(False),
        "--detach",
        "--name",
        NAME,
        "--label",
        LABEL,
        "--gpus",
        '"device=0,1"',
        "--shm-size=2g",
        "--ulimit",
        "memlock=-1:-1",
        "--log-driver=json-file",
        "--log-opt",
        "max-size=16m",
        "--log-opt",
        "max-file=2",
        "-e",
        "PYTHONHASHSEED=0",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "TRANSFORMERS_OFFLINE=1",
        "-e",
        "VLLM_NO_USAGE_STATS=1",
        "-e",
        "DO_NOT_TRACK=1",
    ]
    if mode in ("private", "shared"):
        ports.extend([8080, 8081])
    if mode == "shared":
        args.extend(["--tmpfs", f"{runtime.L2}:rw,noexec,nosuid,nodev,size=8g,mode=1777"])
    for port in ports:
        args.extend(["--publish", f"127.0.0.1:{port}:{port}"])
    return [*args, image_id, "/kvcue.py", mode]


def running():
    return command(
        "docker",
        "ps",
        "-q",
        "--no-trunc",
        "--filter",
        f"name=^/{NAME}$",
        "--filter",
        f"label={LABEL}",
    )


def stop(container):
    if container:
        subprocess.run(["docker", "stop", "--time", "20", container], check=True, timeout=30)


def read(port, path):
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", f"/{path}")
        with conn.getresponse() as response:
            if response.status != 200:
                raise OSError("Service not ready")
            return response.read(16 * 1024**2)
    finally:
        conn.close()


def ready(mode):
    models = json.loads(read(8000, "v1/models"))["data"]
    if not any(model["id"] == runtime.MODEL for model in models):
        return False
    for i in range(2):
        metrics = read(8090 + i, "metrics")
        if not any(
            row.startswith(b"vllm:") and b'worker_id="' in row for row in metrics.splitlines()
        ):
            return False
        if mode in ("private", "shared"):
            status = json.loads(read(8080 + i, "status"))
            if status["chunk_size"] != runtime.CHUNK:
                raise RuntimeError("LMCache negotiated a different chunk size")
            if not status.get("registered_gpu_ids"):
                return False
            contexts = list(status["cache_context_meta"].values())
            if (
                len(contexts) != 1
                or contexts[0]["model_name"] != runtime.CACHE_MODEL
                or contexts[0]["world_size"] != 1
            ):
                raise RuntimeError("Expected one TP1 Qwen3 registration per LMCache server")
        if mode == "shared":
            paths = json.loads(read(8080 + i, "openapi.json"))["paths"]
            if "post" not in paths.get("/cache/prefetches", {}):
                raise RuntimeError("LMCache prefetch API unavailable")
    return True


def start(mode):
    container = command(*launch(mode, check()), timeout=30)
    try:
        until = time.monotonic() + 600
        while time.monotonic() < until:
            if running() != container:
                raise RuntimeError("Serving container exited before readiness")
            try:
                if ready(mode):
                    print(f"KVCue {mode} stack ready on 127.0.0.1:8000")
                    return container
            except (OSError, HTTPException, json.JSONDecodeError):
                pass
            time.sleep(2)
        raise RuntimeError("Serving stack readiness timed out")
    except BaseException:
        if running() == container:
            try:
                subprocess.run(["docker", "logs", "--tail", "40", container], timeout=10)
            finally:
                stop(container)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="action", required=True)
    for action in ("check", "prepare", "plan", "stop"):
        choices.add_parser(action)
    choices.add_parser("start").add_argument("mode", choices=runtime.MODES)
    args = parser.parse_args()
    if args.action == "plan":
        print(
            json.dumps(
                {
                    "image": IMAGE,
                    "packages": runtime.VERSIONS,
                    "model": runtime.MODEL,
                    "revision": runtime.REVISION,
                    "lifetime_s": runtime.LIFETIME,
                    **{mode: runtime.commands(mode) for mode in runtime.MODES},
                },
                indent=2,
            )
        )
        return
    host()
    if args.action == "start":
        start(args.mode)
    elif args.action == "stop":
        stop(running())
    elif args.action == "prepare":
        prepare()
    else:
        check()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError, KeyError, ValueError) as exc:
        sys.exit(f"Stack error: {exc}")
