"""Measure local hint sensitivity to offered traffic and background placement in BLIS."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kvcue.experiments.load_report import summarize
from kvcue.experiments.local_load import SHAPES, backend, conditions, workload
from kvcue.experiments.paired import environment
from kvcue.experiments.runner import run


def collect(root: Path, seeds: list[int], count: int, jobs: int, replicate: bool):
    if not seeds or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**63 for s in seeds):
        raise ValueError("use distinct nonnegative 63-bit seeds")
    if not 100 <= count <= 10000 or count % 4:
        raise ValueError("requests must be a multiple of four from 100 to 10000")
    if jobs < 1:
        raise ValueError("use at least one job")
    root.mkdir(exist_ok=False, parents=True)
    spec = dict(
        schema=1,
        study="local-load",
        seeds=seeds,
        requests=count,
        environment=environment(),
        replicate=replicate,
    )
    (root / "study.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    def pair(case):
        shape, seed, gap, policy, burst = case
        folder = root / policy / shape / ("burst" if burst else str(gap)) / str(seed)
        trace = workload(seed, count, gap * 1000, shape, burst)
        for enabled, label in ((False, "off"), (True, "on")):
            run(trace, backend(enabled, policy), folder / label)
        return folder

    policies, levels = conditions(replicate)
    cases = [
        (shape, seed, gap, policy, burst)
        for policy in policies
        for gap, burst in levels
        for shape in SHAPES
        for seed in seeds
    ]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i, folder in enumerate(pool.map(pair, cases), 1):
            print(f"Pair {i}/{len(cases)}  {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--replicate", action="store_true", help="repeat 3 rates on seeds 47–56")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--summarize", type=Path, help="recheck existing results offline")
    args = parser.parse_args()
    try:
        if args.summarize:
            print(summarize(args.summarize))
            return
        root = args.out or Path("runs/local-load-repeat" if args.replicate else "runs/local-load")
        seeds = args.seeds or list(range(47, 57) if args.replicate else range(42, 47))
        collect(root, seeds, args.requests, args.jobs, args.replicate)
        print(summarize(root))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
