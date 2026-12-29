"""Read or compare saved experiment reports without starting a simulator."""

import argparse
import json
from pathlib import Path

from kvcue.contracts import Result
from kvcue.experiments.metrics import summarize
from kvcue.experiments.reporting import Report, compare
from kvcue.experiments.runner import validate
from kvcue.experiments.workload import load_trace


def load_report(path: Path) -> Report:
    """Rebuild from the portable artifacts, including runs saved before report.md."""
    trace = load_trace(path / "trace.json")
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or summary.get("protocol") != 1:
        raise ValueError(f"{path}: expected a protocol 1 summary")
    if not isinstance(summary.get("backend"), dict) or not summary["backend"].get("name"):
        raise ValueError(f"{path}: missing backend information")
    with (path / "results.jsonl").open(encoding="utf-8") as stream:
        rows = [Result(**json.loads(line)) for line in stream]
    validate(trace, rows)
    if summary.get("seed") != trace.seed or summary.get("metrics") != summarize(rows):
        raise ValueError(f"{path}: summary does not match the trace and request results")
    return Report(trace, rows, summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="saved run directory")
    parser.add_argument("--compare", type=Path, help="second run on the same input trace")
    args = parser.parse_args()
    try:
        first = load_report(args.run)
        if args.compare:
            text = compare(first, load_report(args.compare), str(args.run), str(args.compare))
        else:
            text = first.render()
        print(text, end="")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
