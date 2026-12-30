"""Study shared write filtering, capped prefetch and demand-time KV read decisions."""

import argparse
import subprocess
from pathlib import Path

from kvcue.adapters.blis_storage import DEVICES
from kvcue.experiments.policy_report import summarize
from kvcue.experiments.policy_study import PolicyPlan, execute
from kvcue.experiments.prefix_workload import PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help="new output directory, default runs/policy-study")
    parser.add_argument("--tokens", type=int, help="prefix tokens, default 1024")
    parser.add_argument("--spacing", type=int, help="arrival gap multiplier, default 6")
    parser.add_argument("--seeds", type=int, nargs="+", help="paired workload seeds, default 42")
    parser.add_argument("--requests", type=int, help="requests per replay, default 400")
    parser.add_argument("--device", choices=DEVICES, help="default nvme_gen4")
    parser.add_argument("--profile", choices=PROFILES, help="default mixed")
    parser.add_argument("--rate-mib-s", type=int, help="total speculative MiB/s, default 256")
    parser.add_argument("--burst-mib", type=int, help="initial and maximum credit, default 320 MiB")
    parser.add_argument("--shared-mib", type=int, help="shared KV capacity, default 8192 MiB")
    parser.add_argument("--demand-only", action="store_true", help="omit both predictors")
    parser.add_argument(
        "--projected", action="store_true", help="also test live link and queue projections"
    )
    parser.add_argument("--jobs", type=int, help="parallel simulator processes, default 1")
    parser.add_argument(
        "--summarize", type=Path, help="audit existing runs and rebuild reports offline"
    )
    args = vars(parser.parse_args())
    try:
        if "summarize" in args:
            root = args.pop("summarize")
            if args:
                parser.error("--summarize uses the saved plan. Pass it alone.")
        else:
            root = args.pop("out", Path("runs/policy-study"))
            jobs = args.pop("jobs", 1)
            if "seeds" in args:
                args["seeds"] = tuple(args["seeds"])
            execute(root, PolicyPlan(**args), jobs)
        report = summarize(root)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(report.partition("## Individual reports")[0])
    print(f"Full study saved in {root / 'report.md'}")


if __name__ == "__main__":
    main()
