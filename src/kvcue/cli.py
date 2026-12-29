"""Run KVCue's local-cache baseline or replay a saved workload."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from kvcue.adapters.blis import BlisBackend
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate, load_trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blis",
        type=Path,
        default=os.getenv("KVCUE_BLIS", ".tools/blis"),
        help="BLIS executable (default KVCUE_BLIS or .tools/blis)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/blis"),
        help="directory with scenario.yaml and load-only.yaml (default configs/blis)",
    )
    parser.add_argument("--seed", type=int, help="generator seed (default 42)")
    parser.add_argument("--requests", type=int, help="generated request count (default 1000)")
    parser.add_argument("--trace", type=Path, help="replay an existing trace.json")
    parser.add_argument("--workers", type=int, default=2, help="simulated replicas (default 2)")
    parser.add_argument(
        "--out", type=Path, help="save files in a new directory (default print summary only)"
    )
    args = parser.parse_args()
    if args.trace and (args.seed is not None or args.requests is not None):
        parser.error("--trace cannot be combined with --seed or --requests")
    try:
        if args.trace:
            trace = load_trace(args.trace)
        else:
            trace = generate(
                42 if args.seed is None else args.seed,
                1000 if args.requests is None else args.requests,
            )
        backend = BlisBackend(args.blis, args.config, args.workers)
        if args.out:
            report = run(trace, backend, args.out)
        else:
            with TemporaryDirectory() as temp:
                report = run(trace, backend, Path(temp) / "run")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
