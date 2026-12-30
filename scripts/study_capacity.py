"""Compare local controls and shared storage capacities on paired BLIS workloads."""

import argparse
import subprocess
from pathlib import Path

from kvcue.experiments.capacity import Plan, execute
from kvcue.experiments.capacity_report import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory, defaults to runs/capacity-study")
    parser.add_argument("--seeds", type=int, nargs="+", help="default 42")
    parser.add_argument("--requests", type=int, help="demand per replay, default 1000")
    parser.add_argument(
        "--capacities-mib", type=int, nargs="+", help="default 512 1024 2048 4096 8192"
    )
    parser.add_argument("--jobs", type=int, help="concurrent BLIS processes, default 1")
    parser.add_argument(
        "--summarize", type=Path, metavar="RUN", help="rebuild summaries from a saved plan and runs"
    )
    args = parser.parse_args()
    defaults = Plan()
    try:
        if args.summarize:
            if any(v is not None for k, v in vars(args).items() if k != "summarize"):
                parser.error("--summarize takes settings from the saved plan. Use it alone.")
            root = args.summarize
        else:
            root = args.out or Path("runs/capacity-study")
            plan = Plan(
                tuple(args.seeds or defaults.seeds),
                tuple(args.capacities_mib or defaults.capacities_mib),
                defaults.requests if args.requests is None else args.requests,
            )
            execute(root, plan, 1 if args.jobs is None else args.jobs)
        report = summarize(root)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(report.partition("## Individual reports")[0])
    print(f"Full study saved in {root / 'report.md'}")


if __name__ == "__main__":
    main()
