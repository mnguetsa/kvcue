"""Compare client hints, server predictions and routing controls on matched demand."""

import argparse
import subprocess
from pathlib import Path

from kvcue.experiments.prefix_report import summarize
from kvcue.experiments.prefix_study import PrefixPlan, execute
from kvcue.experiments.prefix_workload import PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help="new directory, defaults to runs/prefix-study")
    parser.add_argument("--seeds", type=int, nargs="+", help="default 42")
    parser.add_argument(
        "--lengths", type=int, nargs="+", help="prefix tokens, default 256 512 1024 2048"
    )
    parser.add_argument(
        "--spacings", type=int, nargs="+", help="arrival time multipliers, default 1 6"
    )
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", help="default mixed")
    parser.add_argument("--requests", type=int, help="requests per workload, default 400")
    parser.add_argument("--shared-mib", type=int, help="shared capacity in MiB, default 8192")
    parser.add_argument("--jobs", type=int, help="independent simulator processes, default 1")
    parser.add_argument(
        "--summarize", type=Path, metavar="RUN", help="validate and rebuild saved reports"
    )
    args = vars(parser.parse_args())
    try:
        if "summarize" in args:
            root = args.pop("summarize")
            if args:
                parser.error("--summarize uses the saved plan. Pass it alone.")
        else:
            root = args.pop("out", Path("runs/prefix-study"))
            jobs = args.pop("jobs", 1)
            plan = PrefixPlan(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in args.items()}
            )
            execute(root, plan, jobs)
        report = summarize(root)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(report.partition("## Individual reports")[0])
    print(f"Full study saved in {root / 'report.md'}")


if __name__ == "__main__":
    main()
