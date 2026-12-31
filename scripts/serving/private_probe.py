"""Verify same-worker host restores on an isolated Dynamo deployment without shared L2."""

import argparse
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kvcue.serving.dynamo import Dynamo
from kvcue.serving.metrics import changes
from kvcue.serving.plan import CHUNK, MODEL, REVISION, tokens
from kvcue.serving.probes import Endpoints

EXTERNAL = "vllm:external_prefix_cache_hits_total"
LOCAL = "vllm:prefix_cache_hits_total"


def probe(report, endpoints):
    seed = report["seed"]
    host = not report["gpu_only"]
    api = Dynamo(f"http://127.0.0.1:{endpoints.frontend}", timeout=5)
    api.check(MODEL)
    api.generate(MODEL, tokens(seed, "discover", 0, 32), "", 1)

    def snapshot():
        return endpoints.metrics(host)

    before = report["before"] = snapshot()
    a, b = report["workers"] = tuple(before)
    rows = report["requests"] = {}

    def send(name, node, group, scope=""):
        ids = tokens(seed, "private-probe", group, CHUNK)
        ids += tokens(seed, "probe-tail", len(rows), 16)
        rows[name] = api.generate(MODEL, ids, scope, 1, worker=node)

    send("a_cold", a, 0)
    send("a_repeat", a, 0)
    send("b_unseen", b, 0)
    send("a_private", a, 1, "tenant-a")
    send("a_wrong_scope", a, 1, "tenant-b")
    send("a_same_scope", a, 1, "tenant-a")
    primed = report["primed"] = snapshot()
    report["prime_delta"] = changes(before, primed)

    # Fifteen full GPU blocks per unrelated prompt, below the 256-token
    # LMCache publication threshold. This leaves both host prefixes intact.
    count = (report["gpu_blocks"] + 14) // 15 + 7
    report["pressure"] = dict(requests=count, prompt_tokens=240, concurrency=6)

    def pressure(i):
        return api.generate(MODEL, tokens(seed, "pressure", i, 240), "", 1, worker=a)

    start = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(pressure, range(count)))
    report["pressure"].update(
        elapsed_ms=(time.monotonic() - start) * 1000,
        completed=len(results),
        cold=sum(r["cached_tokens"] == 0 for r in results),
    )
    evicted = report["after_pressure"] = snapshot()
    report["pressure_delta"] = changes(primed, evicted)
    send("a_restore", a, 0)
    restored = report["after_restore"] = snapshot()
    delta = report["restore_delta"] = changes(evicted, restored)
    send("a_new_scope", a, 1, "tenant-c")
    send("a_private_restore", a, 1, "tenant-a")
    end = report["after"] = snapshot()
    report["private_delta"] = changes(restored, end)

    expected = dict(
        a_cold=0,
        a_repeat=CHUNK,
        b_unseen=0,
        a_private=0,
        a_wrong_scope=0,
        a_same_scope=CHUNK,
        a_restore=CHUNK if host else 0,
        a_new_scope=0,
        a_private_restore=CHUNK if host else 0,
    )
    checks = {name: rows[name]["cached_tokens"] == n for name, n in expected.items()}
    checks["pressure_cold"] = report["pressure"]["cold"] == count
    checks["restore_gpu_miss"] = delta[a].get(LOCAL) == 0
    checks["restore_external"] = delta[a].get(EXTERNAL, 0) == (CHUNK if host else 0)
    checks["one_restore_request"] = delta[a].get("vllm:request_success_total") == 1
    checks["no_l2_activity"] = all(
        value == 0
        for counters in changes(before, end).values()
        for key, value in counters.items()
        if key.startswith("lmcache_mp_l2_")
    )
    report["checks"] = checks
    report["passed"] = all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--seed", type=int, default=secrets.randbits(42))
    parser.add_argument("--gpu-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.blocks <= 32768:
        parser.error("--blocks must be in [1, 32768]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        model=MODEL,
        revision=REVISION,
        seed=args.seed,
        gpu_blocks=args.blocks,
        gpu_only=args.gpu_only,
        passed=False,
    )
    start = time.monotonic()
    with args.out.open("x") as stream:
        try:
            probe(report, Endpoints())
        except Exception as exc:
            report["error"] = type(exc).__name__
            raise
        finally:
            report["elapsed_s"] = time.monotonic() - start
            print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "checks": report["checks"],
                "elapsed_s": report["elapsed_s"],
                "out": str(args.out),
            }
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
