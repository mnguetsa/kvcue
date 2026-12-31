"""Measure matched streaming trials on one dedicated staging worker.

This fills the GPU cache. Set LIVE_WORKER_PORT and VLLM_API_KEY. Each length
gets a new smart service. At 2048 tokens a second service tests tuned admission.
"""

import argparse
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import httpx
from live_stream import HISTORIES
from live_system import HOST, ROOT, configured_service


def record_worker(out: Path) -> str:
    """Record the local worker's version once and check it on subsequent sweeps."""
    port = os.getenv("LIVE_WORKER_PORT", "")
    if not port.isdecimal() or len(port) > 5 or not 1 <= int(port) <= 65535:
        raise ValueError("set LIVE_WORKER_PORT to a worker port")
    key = os.getenv("VLLM_API_KEY")
    if not key:
        raise ValueError("set VLLM_API_KEY")
    try:
        response = httpx.get(
            f"http://{HOST}:{int(port)}/version",
            headers={"Authorization": f"Bearer {key}"},
            trust_env=False,
            follow_redirects=False,
            timeout=5,
        )
        body = response.json() if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        raise ValueError("could not read worker version") from None
    version = body.get("version") if isinstance(body, dict) else None
    if (
        not isinstance(version, str)
        or len(version) > 64
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+[a-zA-Z0-9.+_-]*", version)
        or key in version
    ):
        raise ValueError("invalid worker version response")
    path = out / "worker.json"
    evidence = {"version": version}
    try:
        with path.open("x", encoding="utf-8") as file:
            print(json.dumps(evidence), file=file)
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != evidence:
            raise ValueError("worker version differs from existing sweep") from None
    return version


def config(port, endpoint, *, tuned=False):
    # Reproduce the admission settings used for the measured 2,048-token histories.
    limits = "min_history_tokens = 512\nmin_missing_tokens = 512\n" if tuned else ""
    return f"""[settings]
mode = "smart"
allowed_hints = ["typing", "resume"]
{limits}[tenants]
demo = "KVCUE_APP_TOKEN"
[residency]
max_blocks_per_worker = 131072
[workers.default]
base_url = "http://{HOST}:{port}"
model = "Qwen/Qwen3-0.6B"
api_key_env = "VLLM_API_KEY"
kv_events_endpoint = {json.dumps("ipc://" + str(endpoint))}
kv_events_topic = "kv"
"""


def measure(command, env, report, progress):
    """Stream only JSON records. A file for stdout avoids blocking on a large report."""
    private = [env[k] for k in ("KVCUE_APP_TOKEN", "VLLM_API_KEY")]

    def clean(line):
        data = json.loads(line)
        if not isinstance(data, dict) or any(value in str(data) for value in private):
            raise ValueError
        return data

    with (
        tempfile.TemporaryFile() as output,
        subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.PIPE
        ) as child,
    ):
        try:
            for line in child.stderr:
                print(json.dumps(clean(line)), file=progress, flush=True)
            status = child.wait()
        except BaseException:
            child.kill()
            raise
        output.seek(0)
        data = clean(output.read())
        print(json.dumps(data), file=report, flush=True)
        return status == 0 and data.get("pass") is True


def run(args, length):
    env = dict(os.environ, KVCUE_APP_TOKEN=secrets.token_urlsafe(32))
    env.pop("PYTHONPATH", None)
    port = int(env["LIVE_WORKER_PORT"])
    command = [
        sys.executable,
        str(ROOT / "tools/live_stream.py"),
        "--history-tokens",
        str(length),
        "--pairs",
        str(args.pairs),
    ]
    with ExitStack() as stack:
        report = stack.enter_context((args.out / f"{length}.json").open("x", encoding="utf-8"))
        progress = stack.enter_context((args.out / f"{length}.jsonl").open("x", encoding="utf-8"))
        default = stack.enter_context(configured_service(env, config(port, args.socket)))
        if length < 4096:
            tuned = stack.enter_context(
                configured_service(env, config(port, args.socket, tuned=True))
            )
            command.extend(["--tuned-port", tuned["LIVE_SERVICE_PORT"]])
        return measure(command, default, report, progress)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, choices=HISTORIES, default=HISTORIES)
    parser.add_argument("--pairs", type=int, default=100)
    args = parser.parse_args(argv)
    if not 4 <= args.pairs <= 100 or args.pairs % 4:
        parser.error("--pairs must be a multiple of four from 4 to 100")
    if len(set(args.lengths)) != len(args.lengths):
        parser.error("choose each length once")
    if not args.socket.is_absolute() or not args.socket.is_socket():
        parser.error("--socket must point to an existing absolute IPC socket")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any((args.out / f"{n}.{ext}").exists() for n in args.lengths for ext in ("json", "jsonl")):
        parser.error("output already exists for a requested length")
    try:
        record_worker(args.out)
    except ValueError as exc:
        parser.error(str(exc) if type(exc) is ValueError else "invalid worker metadata")
    failed = False
    for length in args.lengths:
        print(f"Running {length} tokens, {args.pairs} matched trials", flush=True)
        try:
            passed = run(args, length)
        except Exception as exc:
            print("FAIL", length, type(exc).__name__, flush=True)
            return 1
        print("PASS" if passed else "FAIL", length, flush=True)
        failed |= not passed
    return int(failed)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:
        print("FAIL", type(exc).__name__, flush=True)
        raise SystemExit(1) from None
