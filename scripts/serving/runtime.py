"""Commands for the two-replica experiment. Executed inside the pinned container."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHTS_SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
VERSIONS = {"ai-dynamo": "1.8.0", "vllm": "0.35.0", "lmcache": "0.5.8"}
HUB = Path("/tmp/kvcue-hf/hub")
# LMCache encodes the engine path, tags and chunk ID in one filename.
# The full Hugging Face snapshot path exceeds tmpfs's 255-byte name limit.
CACHE_MODEL = "/tmp/qwen3-0.6b"
L2 = "/kvcue-l2"
CHUNK = 256
LIFETIME = 7200
MODES = ("local", "private", "shared")
FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
)


def verify_packages():
    for package, expected in VERSIONS.items():
        actual = version(package)
        if actual.split("+")[0] != expected:
            raise RuntimeError(f"Expected {package} {expected}, found {actual}")


def prepare():
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(MODEL, revision=REVISION, allow_patterns=list(FILES), cache_dir=HUB)
    )
    for name in FILES:
        if not (snapshot / name).is_file():
            raise RuntimeError(f"Incomplete snapshot, missing {name}")
    with (snapshot / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise RuntimeError("Unexpected weights checksum")
    # Dynamo resolves the bare model ID for tokenization. Limit this private HF
    # cache to the pinned snapshot even when a client asks for the main ref.
    refs = snapshot.parents[1] / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(REVISION)


def commands(mode):
    """Produce commands without importing GPU libraries on the host."""
    if mode not in MODES:
        raise ValueError("Choose local, private or shared")
    common = ["--discovery-backend", "file"]
    servers = []
    workers = []
    for i in range(2):
        device = {"CUDA_VISIBLE_DEVICES": str(i)}
        events = {
            "publisher": "zmq",
            "topic": "kv-events",
            "endpoint": f"tcp://*:{20080 + i}",
            "enable_kv_cache_events": True,
        }
        args = [
            "python3",
            "-m",
            "dynamo.vllm",
            *common,
            "--model",
            CACHE_MODEL,
            "--served-model-name",
            MODEL,
            "--revision",
            REVISION,
            "--tokenizer-revision",
            REVISION,
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "1",
            "--enforce-eager",
            "--enable-prefix-caching",
            "--block-size",
            "16",
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "8",
            "--gpu-memory-utilization",
            "0.65",
            "--disable-hybrid-kv-cache-manager",
            "--kv-events-config",
            json.dumps(events),
        ]
        if mode in ("private", "shared"):
            port = 5555 + i
            server = [
                "lmcache",
                "server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--http-host",
                "0.0.0.0",
                "--http-port",
                str(8080 + i),
                "--l1-size-gb",
                "2",
                "--no-l1-use-lazy",
                "--eviction-policy",
                "LRU",
                "--chunk-size",
                str(CHUNK),
            ]
            if mode == "shared":
                adapter = {"type": "fs", "base_path": L2, "shared": True}
                server.extend(["--l2-adapter", json.dumps(adapter)])
            servers.append((device, server))
            connector = {
                "kv_connector": "LMCacheMPConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "lmcache.mp.host": "127.0.0.1",
                    "lmcache.mp.port": port,
                },
            }
            args.extend(["--kv-transfer-config", json.dumps(connector)])
        env = {
            **device,
            "DYN_SYSTEM_PORT": str(8090 + i),
            "VLLM_NIXL_SIDE_CHANNEL_PORT": str(20096 + i),
        }
        workers.append((env, args))
    frontend = [
        "python3",
        "-m",
        "dynamo.frontend",
        *common,
        "--router-mode",
        "kv",
        "--router-min-initial-workers",
        "2",
        "--http-host",
        "0.0.0.0",
        "--http-port",
        "8000",
    ]
    return servers, [({}, frontend), *workers]


def serve(mode):
    snapshot = HUB / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    Path(CACHE_MODEL).symlink_to(snapshot, target_is_directory=True)
    servers, serving = commands(mode)
    processes = []
    os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
    deadline = time.monotonic() + LIFETIME

    def ensure_running():
        for process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"{process.args[:3]} exited with code {process.returncode}")

    def shutdown(_sig, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    try:
        for env, args in servers:
            processes.append(subprocess.Popen(args, env={**os.environ, **env}))
        limit = time.monotonic() + 120
        for i in range(len(servers)):
            while time.monotonic() < limit:
                ensure_running()
                try:
                    with urlopen(f"http://127.0.0.1:{8080 + i}/healthcheck", timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("LMCache failed to become ready")
        for env, args in serving:
            processes.append(subprocess.Popen(args, env={**os.environ, **env}))
        while time.monotonic() < deadline:
            ensure_running()
            time.sleep(1)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        end = time.monotonic() + 12
        for process in processes:
            try:
                process.wait(timeout=max(0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    verify_packages()
    if sys.argv[1] == "prepare":
        prepare()
    else:
        serve(sys.argv[1])
