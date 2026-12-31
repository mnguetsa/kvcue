"""Run all live probes on two dedicated vLLM workers. This fills both GPU caches."""

import argparse
import json
import os
import secrets
import signal
import socket
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen, TimeoutExpired

import httpx

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
PRIVATE = ("KVCUE_APP_TOKEN", "KVCUE_OTHER_TOKEN", "VLLM_API_KEY", "LIVE_IPC_DIR")


@contextmanager
def service(env, workers):
    if not workers:
        yield env
        return
    config = """[settings]
mode = "smart"
allowed_hints = ["typing", "resume"]
[observability]
decision_log = "off"
[tenants]
demo = "KVCUE_APP_TOKEN"
other = "KVCUE_OTHER_TOKEN"
"""
    for i, name in enumerate(workers):
        port = int(env["LIVE_WORKER_PORT"]) + i
        endpoint = f"ipc://{env['LIVE_IPC_DIR']}/w{i}.sock"
        config += f"""[workers.{name}]
base_url = "http://{HOST}:{port}"
model = "Qwen/Qwen3-0.6B"
api_key_env = "VLLM_API_KEY"
kv_events_endpoint = {json.dumps(endpoint)}
"""
    with configured_service(env, config) as child:
        yield child


@contextmanager
def configured_service(env, config):
    """Run a fresh loopback service until the caller finishes its measurements."""
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = str(sock.getsockname()[1])
    env = dict(env, LIVE_SERVICE_PORT=port)
    args = [sys.executable, "-m", "kvcue", "serve", "--config", "test.toml"]
    args.extend(["--host", HOST, "--port", port])
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "test.toml").write_text(config)
        with Popen(args, cwd=tmp, env=env, stdout=DEVNULL, stderr=DEVNULL) as process:
            try:
                deadline = time.monotonic() + 20
                with httpx.Client(timeout=2, trust_env=False) as client:
                    while process.poll() is None and time.monotonic() < deadline:
                        try:
                            if client.get(f"http://{HOST}:{port}/readyz").status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        time.sleep(0.1)
                    else:
                        raise TimeoutError
                yield env
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except TimeoutExpired:
                    process.kill()
                    raise
            if process.returncode not in (0, -signal.SIGTERM):
                raise RuntimeError


def probe(name, env, folder):
    print(f"Running {name}", flush=True)
    command = [sys.executable, str(ROOT / "tools" / f"live_{name}.py")]
    try:
        with Popen(
            command, cwd=ROOT, env=env, stdout=PIPE, stderr=DEVNULL, start_new_session=True
        ) as process:
            try:
                raw, _ = process.communicate(timeout=600)
            except BaseException:
                os.killpg(process.pid, signal.SIGKILL)
                raise
        report = json.loads(raw)
        serialized = json.dumps(report)
        if any(json.dumps(env[key])[1:-1] in serialized for key in PRIVATE):
            raise ValueError
        passed = report.get("pass", report.get("ok")) is True and process.returncode == 0
        if not passed:
            report.update({"pass": False, "exit_code": process.returncode})
    except Exception as exc:
        report = {"pass": False, "error": type(exc).__name__}
        passed = False
    (folder / f"live_{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS" if passed else "FAIL", name, flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", action="store_true", required=True)
    parser.parse_args()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if not env.get("VLLM_API_KEY") or not env.get("LIVE_IPC_DIR"):
        parser.error("set VLLM_API_KEY and LIVE_IPC_DIR")
    directory = Path(env["LIVE_IPC_DIR"])
    if not directory.is_absolute() or not all(
        (directory / f"w{i}.sock").is_socket() for i in range(2)
    ):
        parser.error("LIVE_IPC_DIR must be absolute and contain w0.sock and w1.sock")
    if (
        not env.get("LIVE_WORKER_PORT", "").isdigit()
        or not 1 <= int(env["LIVE_WORKER_PORT"]) <= 65534
    ):
        parser.error("set LIVE_WORKER_PORT to the first of two consecutive worker ports")
    env["LIVE_IPC_DIR"] = str(directory)
    for key in PRIVATE[:2]:
        env[key] = secrets.token_urlsafe(32)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="live-", dir=runs))
    print("Reports", folder, flush=True)
    failed = []
    for workers, names in [
        ((), ("sdk", "service")),
        (("default",), ("chat", "stream")),
        (("a", "b"), ("cache",)),
        ((), ("fallback",)),
    ]:
        try:
            with service(env, workers) as child:
                for name in names:
                    if not probe(name, child, folder):
                        failed.append(name)
        except Exception as exc:
            error = "service or runner error " + type(exc).__name__
            print("FAIL", *names, error, flush=True)
            for name in names:
                path = folder / f"live_{name}.json"
                if not path.exists():
                    path.write_text(json.dumps({"pass": False, "error": error}) + "\n")
                if name not in failed:
                    failed.append(name)
    print("Failed probes " + ", ".join(failed) if failed else "All six probes passed")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
