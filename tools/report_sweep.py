"""Report tests on 2x NVIDIA A100 GPUs from verified sweeps or their published CSV."""

import argparse
import csv
import json
import math
from itertools import groupby
from pathlib import Path

from live_stream import HISTORIES, verify_arm
from summarize_stream import matched_sets, summarize_role

VERSIONS = ("0.35", "0.36")


def load_result(folder, version, length):
    report = json.loads((folder / f"{length}.json").read_text(encoding="utf-8"))
    sets, history, triplets = matched_sets(report, expected=100)
    if history != length or report["lead_ms"] != 1000 or report["seed"] != 42:
        raise ValueError(f"{version} / {length}: unexpected trial setup")
    if triplets != (length < 4096):
        raise ValueError(f"{version} / {length}: unexpected policy comparison")

    # Preserve the shared control once per history and the actual submission order.
    rows = []
    for pair, arms in enumerate(sets, 1):
        if len({arm["short_first"] for arm in arms.values()}) != 1:
            raise ValueError("companion order changed within a matched set")
        row = dict(
            vllm=version,
            history_tokens=length,
            pair=pair,
            order="/".join("default" if key == "typing" else key for key in arms),
            companion_first=int(arms["no_hint"]["short_first"]),
        )
        for name in ("no_hint", "default", "tuned"):
            key = "typing" if not triplets and name == "default" else name
            if key in arms:
                arm = arms[key]
                verify_arm(arm, length, triplets and name == "default")
                row[name + "_ms"] = arm["target"]["ttft_ms"]
                row[name + "_companion_ms"] = arm["companion"]["ttft_ms"]
                row[name + "_cached_tokens"] = arm["target"]["cached_tokens"]
            else:
                row[name + "_ms"] = row[name + "_companion_ms"] = row[name + "_cached_tokens"] = ""
        rows.append(row)
    return rows


def collect(v35, v36):
    if v35.resolve() == v36.resolve():
        raise ValueError("use distinct worker directories")
    for folder, version in zip((v35, v36), VERSIONS, strict=True):
        worker = json.loads((folder / "worker.json").read_text(encoding="utf-8"))
        if not worker["version"].startswith(version + "."):
            raise ValueError(f"expected a vLLM {version} worker")
    return [
        row
        for length in HISTORIES
        for version, folder in zip(VERSIONS, (v35, v36), strict=True)
        for row in load_result(folder, version, length)
    ]


def observations(group, length):
    short = length < 4096
    policies = ["no_hint", "default", "tuned"] if short else ["no_hint", "default"]
    rows = []
    for i, record in enumerate(group, 1):
        if int(record["pair"]) != i or sorted(record["order"].split("/")) != sorted(policies):
            raise ValueError("invalid matched set")
        if not short and any(
            record["tuned" + k] != "" for k in ("_ms", "_companion_ms", "_cached_tokens")
        ):
            raise ValueError("unexpected tuned result")
        pair = {}
        for name in policies:
            hits = int(record[name + "_cached_tokens"])
            if hits != (length if name == policies[-1] else 0):
                raise ValueError("unexpected history reuse")
            other = float(record[name + "_companion_ms"])
            if not math.isfinite(other) or other <= 0:
                raise ValueError("invalid companion TTFT")
            pair[name] = dict(target=dict(ttft_ms=float(record[name + "_ms"]), cached_tokens=hits))
        rows.append(pair)
    if len(rows) != 100:
        raise ValueError("expected 100 matched histories")
    return rows


def tables(rows):
    means = [
        "| Tokens | vLLM | No hint | Default smart | Tuned smart | Reduction |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    spread = [
        "| Tokens | vLLM | 95% interval | Faster out of 100 | p50 | p95 | p99 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = groupby(rows, key=lambda r: (int(r["history_tokens"]), r["vllm"]))
    expected = ((n, v) for n in HISTORIES for v in VERSIONS)
    for (length, version), (key, records) in zip(expected, groups, strict=True):
        if key != (length, version):
            raise ValueError("unexpected history length or worker")
        group = list(records)
        order = [(r["order"], int(r["companion_first"])) for r in group]
        if version == VERSIONS[0]:
            reference = order
        elif order != reference:
            raise ValueError("worker schedules differ")
        pairs = observations(group, length)
        default = summarize_role(pairs, "target", length + 2, "default")
        prepared = default
        if length < 4096:
            prepared = summarize_role(pairs, "target", length + 2, "tuned")
        baseline, warm = prepared["no_hint"], prepared["typing"]
        smart = default["typing"]["mean_ms"]
        tuned = f"{warm['mean_ms']:.1f} ms" if length < 4096 else "—"
        means.append(
            f"| {length:,} | {version} | {baseline['mean_ms']:.1f} ms | {smart:.1f} ms | "
            f"{tuned} | **{prepared['reduction_pct']:.1f}%** |"
        )
        low, high = prepared["reduction_ci95_pct"]
        percentiles = " | ".join(
            f"{baseline[p]:.1f} → {warm[p]:.1f}" for p in ("p50_ms", "p95_ms", "p99_ms")
        )
        spread.append(
            f"| {length:,} | {version} | {low:.1f}% to {high:.1f}% | "
            f"{prepared['paired_wins']} | {percentiles} |"
        )
    return "\n".join(means), "\n".join(spread)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v35", type=Path)
    parser.add_argument("--v36", type=Path)
    parser.add_argument("--csv", type=Path, help="export a new CSV without replacing existing data")
    parser.add_argument("--from-csv", type=Path, help="recalculate from the published CSV")
    parser.add_argument("--details", action="store_true", help="include intervals and percentiles")
    args = parser.parse_args(argv)
    if args.from_csv:
        if args.v35 or args.v36 or args.csv:
            parser.error("--from-csv cannot be combined with worker directories or --csv")
        with args.from_csv.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
    elif args.v35 and args.v36:
        rows = collect(args.v35, args.v36)
    else:
        parser.error("provide both --v35 and --v36 or use --from-csv")
    means, spread = tables(rows)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(means)
    if args.details:
        print("\n" + spread)


if __name__ == "__main__":
    main()
