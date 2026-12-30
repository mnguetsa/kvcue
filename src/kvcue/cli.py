"""Simulate local or shared KV caching with optional client hints."""

import argparse
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from kvcue.adapters.blis import BlisBackend
from kvcue.adapters.blis_routing import POLICIES, Routing
from kvcue.adapters.blis_storage import DEVICES, FAULTS, SharedConfig
from kvcue.experiments.runner import run
from kvcue.experiments.workload import generate, generate_clients, load_trace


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
        help="BLIS scenario and routing configuration (default configs/blis)",
    )
    parser.add_argument("--seed", type=int, help="generator seed (default 42)")
    parser.add_argument("--requests", type=int, help="generated request count (default 1000)")
    parser.add_argument("--trace", type=Path, help="replay an existing trace.json")
    parser.add_argument("--clients", type=int, help="generate a multi-client trace with hints")
    parser.add_argument("--lead-ms", type=int, help="generated hint lead time in ms (default 100)")
    parser.add_argument("--workers", type=int, default=2, help="simulated replicas (default 2)")
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="json",
        help="print a readable report or the protocol summary (default JSON for Python)",
    )
    parser.add_argument("--out", type=Path, help="save report.md and run files in a new directory")
    parser.add_argument("--prefetch", action="store_true", help="enable client hints in a v2 trace")
    parser.add_argument(
        "--preparation",
        choices=("warmup", "transfer", "adaptive"),
        help="hint mechanism (default warmup)",
    )
    parser.add_argument(
        "--expected-lead-ms",
        type=int,
        help="adaptive estimate of advance notice, independent of actual lead (100 ms)",
    )
    parser.add_argument(
        "--routing",
        choices=POLICIES,
        default="load-only",
        help="llm-d worker selection policy (default load-only)",
    )
    parser.add_argument(
        "--kv-event-delay-us",
        type=int,
        default=0,
        help="delay before the router sees KV changes in microseconds",
    )
    parser.add_argument(
        "--explain-routing",
        action="store_true",
        help="save per-worker scores in raw/routing.jsonl (requires --out)",
    )
    group = parser.add_argument_group("variant B")
    group.add_argument("--shared", action="store_true", help="enable on-demand shared storage")
    group.add_argument("--shared-mib", type=int, help="shared capacity in MiB (default 512)")
    group.add_argument("--host-mib", type=int, help="CPU cache per worker in MiB (default 128)")
    group.add_argument("--device", choices=DEVICES, help="BLIS storage device (default nvme_gen4)")
    group.add_argument("--fault", choices=FAULTS, help="inject a shared-storage fault")
    args = parser.parse_args()
    if args.prefetch and args.trace is None and args.clients is None:
        args.trace = Path("configs/traces/multi-client.json")
    if args.trace and any(
        v is not None for v in (args.seed, args.requests, args.clients, args.lead_ms)
    ):
        parser.error("--trace cannot be combined with generation options")
    if args.lead_ms is not None and args.clients is None:
        parser.error("--lead-ms requires --clients")
    if args.explain_routing and not args.out:
        parser.error("--explain-routing requires --out")
    if args.preparation and not args.prefetch:
        parser.error("--preparation requires --prefetch")
    if args.expected_lead_ms is not None and args.preparation != "adaptive":
        parser.error("--expected-lead-ms requires --preparation adaptive")
    try:
        if args.trace:
            trace = load_trace(args.trace)
        else:
            seed = 42 if args.seed is None else args.seed
            count = 1000 if args.requests is None else args.requests
            trace = (
                generate(seed, count)
                if args.clients is None
                else generate_clients(
                    seed, count, args.clients, 100 if args.lead_ms is None else args.lead_ms
                )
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
        if args.preparation in ("transfer", "adaptive"):
            default = os.getenv("KVCUE_BLIS_TRANSFER", ".tools/blis-transfer")
        backend = BlisBackend(
            args.blis or Path(default),
            args.config,
            args.workers,
            shared,
            prefetch=args.prefetch,
            routing=Routing(args.routing, args.kv_event_delay_us, args.explain_routing),
            preparation=args.preparation or "warmup",
            expected_lead_ms=100 if args.expected_lead_ms is None else args.expected_lead_ms,
        )
        with ExitStack() as stack:
            out = args.out or Path(stack.enter_context(TemporaryDirectory())) / "run"
            run(trace, backend, out)
            output = "summary.json" if args.format == "json" else "report.md"
            print((out / output).read_text(encoding="utf-8"), end="")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
