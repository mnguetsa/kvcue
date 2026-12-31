"""Short paired history replay on a dedicated two-worker private-cache stack."""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from kvcue.serving.dynamo import Dynamo
from kvcue.serving.metrics import changes, scrape
from kvcue.serving.plan import MODEL, REVISION, tokens
from kvcue.serving.probes import Endpoints

PREFIX = 7680
GPU = "vllm:prefix_cache_hits_total"
HOST = "vllm:external_prefix_cache_hits_total"
SUCCESS = "vllm:request_success_total"


def wait_until(target):
    time.sleep(max(0, target - time.monotonic()))


def replay(out, seed):
    ep = Endpoints()
    api = Dynamo(f"http://127.0.0.1:{ep.frontend}", timeout=20)
    api.check(MODEL)
    api.generate(MODEL, tokens(seed, "discover", 0, 32), "", 1)

    def counters():
        return ep.metrics(False)

    nodes = tuple(counters())
    blocks = [int(re.search(r'num_gpu_blocks="(\d+)"', scrape(p))[1]) for p in ep.workers]
    if min(blocks) * 16 < PREFIX * 7 or max(blocks) > 32768:
        raise ValueError("Unexpected GPU cache size")
    info = dict(model=MODEL, revision=REVISION, seed=seed, blocks=blocks, history=PREFIX)
    (out / "plan.json").write_text(json.dumps(info, indent=2))
    start = time.monotonic()

    def save(row):
        with (out / "observations.jsonl").open("a") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        print(round(time.monotonic() - start, 1), row["phase"], row.get("index"), flush=True)

    def send(node, prompt, deadline):
        wait_until(deadline)
        sent = time.monotonic()
        r = api.generate(MODEL, prompt, "", 1, worker=nodes[node])
        end = time.monotonic()
        if not r["prompt_verified"] or r["cached_tokens"] is None or r["output_tokens"] != 1:
            raise ValueError("Unverified request")
        return dict(
            node=node,
            cached=r["cached_tokens"],
            ttft_ms=r["ttft_ms"],
            lag_ms=1000 * (sent - deadline),
            finish_ms=1000 * (end - deadline),
        )

    def history(i):
        return tokens(seed, "history", i, PREFIX)

    def prime(indices):
        for i in indices:
            prompt = history(i) + tokens(seed, "prime", i, 16)
            jobs = [pool.submit(send, n, prompt, time.monotonic()) for n in range(2)]
            rows = [j.result() for j in jobs]
            if any(r["cached"] for r in rows):
                raise ValueError("Expected new histories")
            save(dict(phase="prime", index=i, requests=rows))

    def displace(size):
        # Sub-chunk prompts avoid new host writes. Verify actual restores separately.
        count = (max(blocks) * 16 + size - 1) // size + 7

        def pressure(i):
            ids = tokens(seed, f"pressure-{size}", i // 2, size)
            return send(i % 2, ids, time.monotonic())["cached"]

        hits = list(pool.map(pressure, range(2 * count)))
        if any(hits):
            raise ValueError("Pressure prompts must be cold")
        save(dict(phase="pressure", per_worker=count, tokens=size))
        time.sleep(0.3)

    def compare(i, lead, case):
        target = i % 2
        before = counters()
        prefix = history(i)
        demand = prefix + tokens(seed, "follow-up", i, 16)
        warm = prefix + tokens(seed, "warm-tail", i, 1)
        hint_at = time.monotonic() + 0.02
        due = hint_at + lead
        # Both demands have an independent deadline even if preparation overruns.
        jobs = [pool.submit(send, n, demand, due) for n in range(2)]
        prep = pool.submit(send, target, warm, hint_at)
        replies = [job.result() for job in jobs]
        prepared = prep.result()
        delta = changes(before, counters())
        rows = []
        for n, response in enumerate(replies):
            counts = delta[nodes[n]]
            if counts[SUCCESS] != 1 + (n == target):
                raise ValueError("Unmatched generation counters")
            rows.append(
                dict(
                    **response,
                    hinted=n == target,
                    gpu=counts[GPU],
                    host=counts.get(HOST, 0),
                    user_ms=response["lag_ms"] + response["ttft_ms"],
                )
            )
        record = dict(
            phase="pair",
            index=i,
            case=case,
            lead_s=lead,
            warm=prepared,
            ready=prepared["finish_ms"] <= lead * 1000,
            demand=rows,
        )
        save(record)
        print(
            case,
            lead,
            [(r["hinted"], round(r["user_ms"], 2), r["cached"], r["gpu"], r["host"]) for r in rows],
            flush=True,
        )

    with ThreadPoolExecutor(12) as pool:
        prime(range(6))
        displace(PREFIX)
        for i, lead in enumerate((1, 1, 3, 3, 10, 10)):
            compare(i, lead, "cold")
        prime((6, 7))
        for i in (6, 7):
            compare(i, 1, "resident")
        prime((8, 9))
        displace(240)
        for i in (8, 9):
            compare(i, 1, "host")


def report(out):
    events = [json.loads(line) for line in (out / "observations.jsonl").read_text().splitlines()]
    pairs = [row for row in events if row["phase"] == "pair"]
    primes = [row for row in events if row["phase"] == "prime"]
    expected = list(range(10))
    if any([r["index"] for r in rows] != expected for rows in (primes, pairs)):
        raise ValueError("Incomplete history measurements")
    lines = [
        "# Paired A100 history replay",
        "",
        "Each row uses the same follow-up on two private-cache workers. "
        "Times include launch lag after the fixed send deadline. The warm-up "
        "starts during the lead interval. Host counts show tokens restored "
        "on demand without hints and at preparation with hints, respectively.",
        "",
        "| State | Lead s | Hinted worker | Host tokens off / warm | "
        "Ready ms | Off ms | Hint ms | Saved ms |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = {}
    for pair in pairs:
        off, on = sorted(pair["demand"], key=lambda r: r["hinted"])
        state = pair["case"]
        warm = pair["warm"]
        gpu = PREFIX if state == "resident" else 0
        host_off, host_on = off["host"], on["host"]
        if state != "host" and (host_off or host_on):
            raise ValueError("Unexpected host retrieval")
        if (
            off["hinted"]
            or not on["hinted"]
            or on["node"] != pair["index"] % 2
            or warm["node"] != on["node"]
            or off["node"] == on["node"]
            or off["cached"] != gpu + host_off
            or warm["cached"] != gpu + host_on
            or off["gpu"] != gpu
            or on["gpu"] != gpu + PREFIX
            or on["cached"] != PREFIX
            or not pair["ready"]
        ):
            raise ValueError(f"Check preparation or tier counters for pair {pair['index']}")
        a, b = off["user_ms"], on["user_ms"]
        if state != "host" or host_off == host_on == PREFIX:
            groups.setdefault(state, []).append((a, b))
        else:
            state = "host (excluded)"
        lines.append(
            f"| {state} | {pair['lead_s']} | {'AB'[on['node']]} | "
            f"{host_off:.0f} / {host_on:.0f} | "
            f"{warm['finish_ms']:.2f} | {a:.2f} | {b:.2f} | {a - b:.2f} |"
        )
    lines += ["", "## Mean time to first token", ""]
    for state, rows in groups.items():
        a, b = (mean(col) for col in zip(*rows, strict=True))
        lines.append(
            f"- {state} ({len(rows)} pairs) {a:.2f} → {b:.2f} ms ({100 * (b / a - 1):+.2f}%)"
        )
    lines += [
        "",
        "Host probes require full restores on both workers for inclusion. "
        "Partial or uneven restores remain visible above.",
        "",
        "These are short synthetic probes on idle workers. No tail estimate.",
    ]
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=943)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        args.out.mkdir(parents=True, exist_ok=False)
        replay(args.out, args.seed)
    print(report(args.out))
