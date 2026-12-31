"""Reconcile each arm with the requested trace before comparing results offline."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from kvcue.experiments.metrics import percentile_rank
from kvcue.serving.metrics import changes
from kvcue.serving.plan import ARMS, CHUNK, KV_BYTES_PER_TOKEN, MODEL, REVISION, Plan, schedule
from kvcue.serving.run import write


def percentile(values, p):
    values = sorted(values)
    return values[percentile_rank(p, len(values)) - 1] if values else None


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_arm(root: Path, arm: str, expected: dict):
    trace = read(root / "trace.json")
    if trace != expected:
        raise ValueError(f"{root} unmatched input trace")
    check = read(root / "probe.json")
    source, target = check["workers"]
    if source == target or check["public_target"]["worker"] != target:
        raise ValueError(f"{root} invalid probe placement")
    if (arm != "local") != bool(check["public_warm"]):
        raise ValueError(f"{root} wrong cache mode")
    public = check["public_target"]["cached_tokens"]
    external = check["target_counters"].get("vllm:external_prefix_cache_hits_total")
    if arm == "local":
        if public or external:
            raise ValueError(f"{root} local-only probe hit remote KV")
    elif check["public_warm"]["found_keys"] < 1 or max(public or 0, external or 0) < CHUNK:
        raise ValueError(f"{root} target reuse probe failed")
    if check["private_cross_worker"]["cached_tokens"] or check["private_local"]["cached_tokens"]:
        raise ValueError(f"{root} failed private isolation")
    publications = read(root / "publication.json")
    if len(publications) != len(trace["publishers"]) or any(
        p["worker"] != source or p["cached_tokens"] for p in publications
    ):
        raise ValueError(f"{root} invalid priming")
    metrics = read(root / "metrics.json")
    delta = changes(metrics["before"], metrics["after"])
    if delta != metrics["delta"] or set(delta) != {source, target}:
        raise ValueError(f"{root} inconsistent counters")

    def rows(name):
        return [json.loads(s) for s in (root / f"{name}.jsonl").read_text().splitlines()]

    demand, pressure, hints = rows("demand"), rows("pressure"), rows("hints")
    for foreground, records, offered in (
        (True, demand, trace["demand"]),
        (False, pressure, trace["pressure"]),
    ):
        for index, (r, req) in enumerate(zip(records, offered, strict=True)):
            at = req["arrival_us"] / 1000 if foreground else req["at_ms"]
            if r["index"] != index or r["scheduled_ms"] != at or r["status"] not in ("ok", "error"):
                raise ValueError(f"{root} inconsistent offered load")
            if r["status"] == "ok" and (
                r["worker"] not in ({source, target} if foreground else {source})
                or not 0 <= r["ttft_ms"] <= r["e2e_ms"]
            ):
                raise ValueError(f"{root} invalid timing or route")
    settings = Plan(**trace["settings"])
    planned = trace[arm] if arm in ("client", "server") else []
    size = settings.prefix_tokens * KV_BYTES_PER_TOKEN
    matched = loaded = unlinked = 0
    durations, leads = [], []
    for h, req in zip(hints, planned, strict=True):
        if any(h[k] != v for k, v in req.items()) or h["target"] != target:
            raise ValueError(f"{root} mismatched signal")
        sent = h["status"] in ("completed", "error", "noop")
        if h["charged_bytes"] != (size if sent else 0):
            raise ValueError(f"{root} incorrect prefetch charge")
        if sent:
            durations.append(h["duration_ms"])
            if h["link"] is not None:
                leads.append(demand[h["link"]]["submitted_ms"] - h["dispatch_ms"])
        if h["status"] == "completed" and not 0 <= h["found_keys"] <= h["total_keys"]:
            raise ValueError(f"{root} impossible prefetch count")
        if not h.get("found_keys"):
            continue
        loaded += 1
        i = h["link"]
        if i is None or h["group"] != trace["demand"][i]["prefix_group"]:
            unlinked += 1
            continue
        use = demand[i]
        # Joint observation only. A matching request might have reused KV anyway.
        if (
            h["finished_ms"] <= use["submitted_ms"] < h["at_ms"] + 500
            and use.get("worker") == target
            and (use.get("cached_tokens") or 0) >= settings.prefix_tokens
        ):
            matched += 1

    ok = [r for r in demand if r["status"] == "ok"]
    times = [r["ttft_ms"] for r in ok]
    # Compare identical unhinted inputs even when the server predicts them.
    links = {h["link"] for h in trace["client"]}
    unhinted = [r["ttft_ms"] for r in ok if r["index"] not in links]
    end = max(
        max(r["finished_ms"] for r in demand), demand[-1]["scheduled_ms"] + settings.pair_gap_ms
    )
    seconds = (end - demand[0]["scheduled_ms"]) / 1000
    waiting = [s["workers"][source].get("vllm:num_requests_waiting") for s in rows("samples")]
    cached = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
    extra = delta[target].get("vllm:external_prefix_cache_hits_total")
    return dict(
        arm=arm,
        seed=trace["seed"],
        scenario=trace["scenario"],
        submitted=len(demand),
        errors=len(demand) - len(ok),
        pressure_errors=sum(r["status"] != "ok" for r in pressure),
        **{f"p{p}_ms": percentile(times, p) for p in (50, 95, 99)},
        p95_unhinted_ms=percentile(unhinted, 95),
        p95_lag_ms=percentile([r["lag_ms"] for r in demand], 95),
        p95_pressure_lag_ms=percentile([r["lag_ms"] for r in pressure], 95),
        goodput_rps=sum(t <= settings.slo_ms for t in times) / seconds,
        window_s=seconds,
        alternate_worker=sum(r["worker"] == target for r in ok),
        max_owner_waiting=max((n for n in waiting if n is not None), default=None),
        cache_observations=len(cached),
        cached_tokens=sum(cached) if cached else None,
        external_tokens_on_target=extra,
        l2_chunks_on_target=delta[target].get(
            "lmcache_mp_l2_prefetch_load_completed_chunks_total",
            delta[target].get("lmcache_mp_l2_prefetch_load_completed_total"),
        ),
        isolation=check["isolation"],
        ttft_sources=dict(Counter(r["ttft_source"] for r in ok)),
        signals=len(hints),
        warm_outcomes=dict(Counter(h["status"] for h in hints)),
        charged_bytes=sum(h["charged_bytes"] for h in hints),
        found_keys=sum(h.get("found_keys", 0) for h in hints),
        loaded=loaded,
        unlinked_loads=unlinked,
        matched=matched,
        median_warm_ms=percentile(durations, 50),
        median_lead_ms=percentile(leads, 50),
        counters=delta,
    )


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def summarize(root):
    manifest = read(root / "study.json")
    if manifest["mode"] != "serving":
        raise ValueError("a schedule is not a hardware result")
    if manifest["schema"] != 1 or (manifest["model"], manifest["revision"]) != (MODEL, REVISION):
        raise ValueError("incompatible serving experiment")
    for key in ("scenarios", "seeds"):
        if not manifest[key] or len(set(manifest[key])) != len(manifest[key]):
            raise ValueError(f"missing or repeated {key}")
    host = read(root / "host.json")
    if host["image"] != manifest["image"] or not host["id"] or len(host["gpus"]) < 2:
        raise ValueError("incomplete host evidence")
    plan = Plan(**manifest["settings"])
    rows = []
    for scenario in manifest["scenarios"]:
        for seed in manifest["seeds"]:
            trace = schedule(plan, seed, scenario)
            if read(root / scenario / str(seed) / "schedule.json") != trace:
                raise ValueError("stored schedule differs from the original plan")
            for arm in ARMS:
                rows.append(read_arm(root / scenario / str(seed) / arm, arm, trace))
    lines = [
        "# Two-worker serving experiment",
        "",
        f"Exploratory results from {len(rows)} runs. Times are milliseconds. "
        f"Goodput counts successful foreground requests at or below {plan.slo_ms} ms TTFT "
        "per second. Missing measurements appear as an em dash.",
        "",
        "| Scenario | Seed | Arm | Errors / sent | p50 | p95 | p99 | Unhinted p95 | "
        "Goodput | Driver lag p95 | Pressure lag p95 | Routed to B | Peak waiting on A |",
        "| --- | ---: | --- |" + " ---: |" * 10,
    ]
    for r in rows:
        values = " | ".join(
            fmt(r[k])
            for k in (
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "p95_unhinted_ms",
                "goodput_rps",
                "p95_lag_ms",
                "p95_pressure_lag_ms",
                "alternate_worker",
                "max_owner_waiting",
            )
        )
        lines.append(
            f"| {r['scenario']} | {r['seed']} | {r['arm']} | "
            f"{r['errors']} / {r['submitted']} | {values} |"
        )
    lines += [
        "",
        "## Paired TTFT changes",
        "",
        "Mean difference in per-seed p95 with range. Negative favors the first arm. "
        "Withhold comparisons with errors, unverified isolation, missing predictor signals "
        "or no observed queue on the busy owner.",
        "",
    ]
    for scenario in manifest["scenarios"]:
        subset = {(r["seed"], r["arm"]): r for r in rows if r["scenario"] == scenario}

        def valid(r):
            return not (
                r["errors"]
                or r["isolation"] != "observed"
                or r["pressure_errors"]
                or r["warm_outcomes"].get("error")
                or (r["scenario"] == "busy-owner" and not r["max_owner_waiting"])
                or (r["arm"] in ("client", "server") and not r["signals"])
            )

        for a, b in (("shared", "local"), ("client", "shared"), ("client", "server")):
            pairs = [(subset[s, a], subset[s, b]) for s in manifest["seeds"]]
            diff = [u["p95_ms"] - v["p95_ms"] for u, v in pairs if valid(u) and valid(v)]
            result = "withheld"
            if len(diff) == len(pairs):
                result = (
                    f"{mean(diff):+.2f} ms ({min(diff):+.2f} to {max(diff):+.2f}, n={len(diff)})"
                )
            lines.append(f"- {scenario} · {a} minus {b} · {result}")
    lines += [
        "",
        "## Cache evidence",
        "",
        "| Scenario | Seed | Arm | Signals | Charged MiB | Warm errors | Positive warms | "
        "Ready + route + hit | B L2 chunks | B external tokens | Isolation |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['scenario']} | {r['seed']} | {r['arm']} | {r['signals']} | "
            f"{r['charged_bytes'] / 2**20:.1f} | {r['warm_outcomes'].get('error', 0)} | "
            f"{r['loaded']} | {r['matched']} | {fmt(r['l2_chunks_on_target'])} | "
            f"{fmt(r['external_tokens_on_target'])} | "
            f"{r['isolation']} |"
        )
    lines += [
        "",
        "Charged bytes are reservations. A positive warm can find keys already in L1. "
        "B L2 chunks counts completed loads on B from both hints and ordinary requests. "
        "B external tokens counts reuse reported by vLLM. "
        "A match also requires timely completion, the same prefix, the warmed worker and "
        "a reported cached prefix. This cannot prove that the warm caused the hit.",
        "",
        "TTFT excludes failed generations. Inspect errors and driver lag before comparing. "
        "Inspect summary.json for pressure failures, counter deltas and missing cache evidence. "
        "A busy-owner run needs observed queueing. Small samples cannot establish tail gains.",
        "",
    ]
    write(root / "summary.json", rows)
    text = "\n".join(lines)
    (root / "report.md").write_text(text, encoding="utf-8")
    return text
