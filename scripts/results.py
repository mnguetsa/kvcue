"""Print the archived per-seed A100 measurements without any serving dependencies."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "docs/data/a100.csv"


def summarize(path=DATA):
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            groups[record["study"], record["scenario"], record["arm"]].append(record)
    lines = ["A100 trials · TTFT in ms, averaged across seeds · counts summed"]
    previous = None
    for (study, scenario, arm), rows in groups.items():
        if previous != (study, scenario):
            previous = study, scenario
            lines += [
                "",
                f"{study} / {scenario}",
                "Policy       Seeds     Mean       p50       p95       p99   ≤150 ms       Hits",
            ]
        metrics = ("mean_ms", "p50_ms", "p95_ms", "p99_ms")
        latency = [mean(float(r[key]) for r in rows) for key in metrics]
        n = sum(int(r["n"]) for r in rows)
        counts = [f"{sum(int(r[key]) for r in rows)}/{n}" for key in ("within_150_ms", "full_hits")]
        lines.append(
            f"{arm:<12}{len(rows):>5}"
            + "".join(f"{t:10.2f}" for t in latency)
            + "".join(f"{c:>11}" for c in counts)
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(summarize())
