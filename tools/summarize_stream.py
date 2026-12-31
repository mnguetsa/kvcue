"""Summarize every pair in a successful live_stream.py report, including misses.

Positive reductions mean shorter waits with typing. The percentile bootstrap
resamples whole, nonoverlapping blocks of four adjacent pair IDs with replacement.
A null interval means fewer than two blocks or an incomplete final block.
"""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import fmean

BLOCK = 4
DRAWS = 10_000
SEED = 617


def reduction(baseline, hinted):
    return round(100 * (1 - hinted / baseline), 4)


def interval(baseline, hinted):
    n = len(baseline)
    if n < 2 * BLOCK or n % BLOCK:
        return None
    blocks = [
        (sum(baseline[i : i + BLOCK]), sum(hinted[i : i + BLOCK])) for i in range(0, n, BLOCK)
    ]
    rng = random.Random(SEED)
    estimates = []
    for _ in range(DRAWS):
        sample = rng.choices(blocks, k=len(blocks))
        base, typing = zip(*sample, strict=True)
        estimates.append(reduction(sum(base), sum(typing)))
    estimates.sort()
    return [estimates[DRAWS // 40 - 1], estimates[39 * DRAWS // 40 - 1]]


def summarize_role(rows, role, prompt_tokens):
    result = {}
    times = []
    for flag, name in ((False, "no_hint"), (True, "typing")):
        values = [pair[flag][role] for pair in rows]
        latencies = [v["ttft_ms"] for v in values]
        hits = [v["cached_tokens"] for v in values]
        if any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in latencies):
            raise ValueError("invalid TTFT")
        if any(type(h) is not int or not 0 <= h <= prompt_tokens for h in hits):
            raise ValueError("invalid cached token count")
        times.append(latencies)
        ranked = sorted(latencies)
        result[name] = dict(
            mean_ms=round(fmean(latencies), 4),
            hits=sum(h > 0 for h in hits),
            cached_tokens_total=sum(hits),
        )
        for p in (50, 95, 99):
            result[name][f"p{p}_ms"] = ranked[(p * len(ranked) - 1) // 100]
    baseline, hinted = times
    result.update(
        reduction_pct=reduction(fmean(baseline), fmean(hinted)),
        reduction_ci95_pct=interval(baseline, hinted),
        paired_wins=sum(b < a for a, b in zip(baseline, hinted, strict=True)),
        ties=sum(b == a for a, b in zip(baseline, hinted, strict=True)),
    )
    return result


def summarize(report, expected=None):
    if not isinstance(report, dict) or report.get("pass") is not True:
        raise ValueError("expected a successful report")
    trials = report["trials"]
    if not isinstance(trials, list) or not trials or len(trials) % 2:
        raise ValueError("expected a nonempty list of complete pairs")
    n = len(trials) // 2
    declared = report.get("pairs", n)
    if type(declared) is not int or n != declared or (expected is not None and n != expected):
        raise ValueError("unexpected pair count")
    history = report.get("history_tokens", 7680)
    if type(history) is not int or history <= 0:
        raise ValueError("invalid history length")
    rows = [{} for _ in range(n)]
    for trial in trials:
        number, flag = trial["pair"], trial["hint"]
        if type(number) is not int or not 1 <= number <= n or type(flag) is not bool:
            raise ValueError("invalid pair number or hint")
        pair = rows[number - 1]
        if flag in pair:
            raise ValueError("duplicate arm")
        pair[flag] = trial
    return dict(
        pairs=n,
        trials=len(trials),
        bootstrap=dict(
            block_pairs=BLOCK, draws=DRAWS if n >= 2 * BLOCK and not n % BLOCK else 0, seed=SEED
        ),
        target=summarize_role(rows, "target", history + 2),
        companion=summarize_role(rows, "companion", 512),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--expect-pairs", type=int)
    args = parser.parse_args(argv)
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        summary = summarize(report, args.expect_pairs)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        # Never echo untrusted report contents.
        parser.error(str(exc) if type(exc) is ValueError else "unreadable or invalid report")


if __name__ == "__main__":
    main()
