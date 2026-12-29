"""Simulate local (A) or shared (B) KV caching on a generated or saved workload."""

import argparse
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_storage import DEVICES, FAULTS, SharedConfig
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate, load_trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blis",
        type=Path,
        help="override the BLIS executable for this variant",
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
        "--format",
        choices=("text", "json"),
        default="json",
        help="print a readable report or the protocol summary (default JSON for Python)",
    )
    parser.add_argument("--out", type=Path, help="save report.md and run files in a new directory")
    group = parser.add_argument_group("variant B")
    group.add_argument("--shared", action="store_true", help="enable on-demand shared storage")
    group.add_argument("--shared-mib", type=int, help="shared capacity in MiB (default 512)")
    group.add_argument("--host-mib", type=int, help="CPU cache per worker in MiB (default 128)")
    group.add_argument("--device", choices=DEVICES, help="BLIS storage device (default nvme_gen4)")
    group.add_argument("--fault", choices=FAULTS, help="inject a shared-storage fault")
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
        options = {
            key: value
            for key in ("shared_mib", "host_mib", "device", "fault")
            if (value := getattr(args, key)) is not None
        }
        if options and not args.shared:
            parser.error("shared storage options require --shared or make shared")
        shared = SharedConfig(**options) if args.shared else None
        default = (
            os.getenv("KVCUE_BLIS_SHARED", ".tools/blis-shared")
            if shared
            else os.getenv("KVCUE_BLIS", ".tools/blis")
        )
        backend = BlisBackend(args.blis or Path(default), args.config, args.workers, shared)
        with ExitStack() as stack:
            out = args.out or Path(stack.enter_context(TemporaryDirectory())) / "run"
            run(trace, backend, out)
            output = "summary.json" if args.format == "json" else "report.md"
            print((out / output).read_text(encoding="utf-8"), end="")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
