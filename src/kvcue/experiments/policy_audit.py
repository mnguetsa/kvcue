"""Audit policy callbacks, paired demand and charged bytes without a simulator."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from kvcue.adapters.blis_policy import summarize_policy
from kvcue.adapters.blis_routing import Routing
from kvcue.adapters.blis_storage import MIB, SharedConfig
from kvcue.adapters.blis_transfer import TRANSFER_VERSION
from kvcue.experiments.paired import measure
from kvcue.experiments.policy_study import Arm, PolicyPlan
from kvcue.experiments.prefix_study import HOST_MIB, LIMITS, policy_trace, prefill_cost
from kvcue.experiments.reporting import Report
from kvcue.gateway.io_policy import IOPolicy, SpeculativeBudget
from kvcue.report import load_report


def _read_events(path: Path):
    with path.open(encoding="utf-8") as src:
        for line in src:
            yield json.loads(line)


def _audit_budget(raw: Path, policy: IOPolicy, report: Report) -> int:
    budget = SpeculativeBudget(policy)
    if report.prefetch:
        rejected = 0
        for e in _read_events(raw / "hints.jsonl"):
            if e["decision"] not in ("transfer", "bandwidth"):
                continue
            size = e["requested_bytes"]
            allowed = budget.reserve(e["dispatch_us"], size)
            if allowed != (e["decision"] == "transfer") or e["read_bytes"] != (
                size if allowed else 0
            ):
                raise ValueError(f"{raw} speculative charge mismatch")
            rejected += not allowed
        if rejected != report.prefetch["decisions"].get("bandwidth", 0):
            raise ValueError(f"{raw} inconsistent bandwidth skips")
    if budget.spent != report.prefetch.get("read_bytes", 0):
        raise ValueError(f"{raw} wrong speculative byte total")
    return budget.spent


def _audit_storage(raw: Path, policy: IOPolicy, report: Report) -> dict:
    spent = _audit_budget(raw, policy, report)
    events = list(_read_events(raw / "policy.jsonl"))
    decisions = {}
    for e in events:
        if e["op"] == "write_check" and policy.filter_writes:
            if (
                0 <= e["skipped"] <= e["blocks"]
                and e["block_bytes"] == report.shared["block_bytes"]
            ):
                continue
        if e["op"] == "demand":
            req = e["request"]
            if req in decisions:
                raise ValueError(f"{raw} duplicate demand decision")
            decisions[req] = e
            decision = policy.decide(
                **{k: e[k] for k in ("blocks", "read_us", "readers", "stage_us", "staging")}
            )
            if all(e[k] == v for k, v in decision.items()):
                continue
        raise ValueError(f"{raw} invalid policy decision")
    io = summarize_policy(policy, events, spent)
    if io != report.summary["backend"].get("io_policy"):
        raise ValueError(f"{raw} mismatched I/O policy or event totals")
    written = added = reads = speculative = rejected = refused = 0
    fetched = Counter()
    for e in _read_events(raw / "storage.jsonl"):
        size = e["block_bytes"]
        if size != report.shared["block_bytes"]:
            raise ValueError(f"{raw} block layout mismatch")
        volume = e["chunks"] * size
        if e["op"] == "read":
            reads += volume
            if e["request"].startswith("transfer_"):
                speculative += volume
            else:
                decision = decisions.get(e["request"])
                if (
                    not decision
                    or not decision["fetch"]
                    or decision["worker"] != e["worker"]
                    or decision["now_us"] > e["submitted_us"]
                ):
                    raise ValueError(f"{raw} demand read without a matching fetch decision")
                fetched[e["request"]] += e["chunks"]
        elif (
            e["op"] == "store"
            and e["chunks"] == e["accepted"]
            and 0 <= e["written"] <= e["accepted"]
        ):
            written += volume
            added += size * e["written"]
        elif (
            e["op"] == "store"
            and e["status"] == "rejected"
            and not e["accepted"]
            and not e["written"]
        ):
            written += volume
            refused += volume
            rejected += 1
        else:
            raise ValueError(f"{raw} invalid storage outcome")
    s = report.shared
    if (written, added, reads, speculative, rejected) != (
        s["store_bytes"],
        s["published_bytes"],
        s["read_bytes"],
        spent,
        s["rejected_stores"],
    ):
        raise ValueError(f"{raw} storage bytes do not reconcile")
    if policy.filter_writes and io["checked_bytes"] != written + io["skipped_bytes"]:
        raise ValueError(f"{raw} write checks do not reconcile")
    if policy.demand == "recompute" and reads != spent:
        raise ValueError(f"{raw} unexpected demand read in recompute control")
    return {
        **io,
        "rejected_bytes": refused,
        "demand_read_requests": len(fetched),
        "size_mismatches": sum(n != decisions[k]["blocks"] for k, n in fetched.items()),
    }


def _audit_config(path: Path, plan: PolicyPlan, arm: Arm, cost: int, report: Report):
    backend = report.summary["backend"]
    if (
        report.metrics["completed"] != plan.requests
        or backend["workers"] != 2
        or backend["block_tokens"] != 16
        or report.routing != Routing("cache-aware").summary("routed.yaml")
    ):
        raise ValueError(f"{path} changed routing, engine or completed demand")
    policy = plan.policy(arm, cost)
    p = report.prefetch
    if policy is None:
        if report.shared or p or "io_policy" in backend:
            raise ValueError(f"{path} changed local control")
        return {}
    s = report.shared
    config = asdict(SharedConfig(plan.shared_mib, HOST_MIB, plan.device))
    if any(s.get(k) != v for k, v in config.items()) or s["peak_bytes"] > plan.shared_mib * MIB:
        raise ValueError(f"{path} changed shared store")
    if arm.signal == "none":
        if p:
            raise ValueError(f"{path} unexpected signals")
    elif (
        p.get("signal_source", "client") != arm.signal
        or p.get("version") != TRANSFER_VERSION
        or p["limits"] != asdict(LIMITS)
        or p["mode"] != "transfer"
        or p["signals"] != len(report.trace.hints)
        or "recompute_us_per_block" in p
    ):
        raise ValueError(f"{path} changed signal policy")
    return _audit_storage(path / "raw", policy, report)


def collect(root: Path, plan: PolicyPlan) -> list[dict]:
    cost = prefill_cost(root, plan.tokens)
    scenario = (root / "config/scenario.yaml").read_bytes()
    identity = None
    records = []
    for seed in plan.seeds:
        trace = plan.inputs(seed)
        folder = Path(f"seed-{seed}")
        reference = root / folder / "shared" / "raw"
        reports = {}
        for arm in plan.arms():
            path = root / folder / arm.name
            report = load_report(path)
            if report.trace != policy_trace(trace, arm.signal):
                raise ValueError(f"{path} changed demand or signal schedule")
            files = ["picker.yaml", "trace.csv"]
            if arm.name != "local":
                files.extend(["routed.yaml", "trace.yaml"])
            if any((path / "raw" / f).read_bytes() != (reference / f).read_bytes() for f in files):
                raise ValueError(f"{path} changed native demand or router")
            backend = report.summary["backend"]
            common = {
                k: v for k, v in backend.items() if k not in ("prefetch", "shared", "io_policy")
            }
            if identity is None:
                identity = common
            if common != identity or (path / "raw/scenario.yaml").read_bytes() != scenario:
                raise ValueError(f"{path} engine or scenario mismatch")
            io = _audit_config(path, plan, arm, cost, report)
            reports[arm.name] = (report, io)
        quarter = max(1, plan.requests // 4)
        # Keep the no-client-hint subset fixed across predictions and controls.
        linked = {h.request_id for h in trace.hints}
        for arm in plan.arms():
            report, io = reports[arm.name]
            control = "shared" if arm.filtered else "raw-shared"
            if arm.demand != "fetch":
                control += "-" + arm.demand
            baseline = reports[control][0] if report.prefetch else None
            relative = folder / arm.name
            rows = report.rows
            no_hint = [r.ttft_us for r in rows if r.request_id not in linked]
            measured = measure(report, root / relative, baseline)
            published = report.shared.get("published_bytes", 0)
            records.append(
                dict(
                    seed=seed,
                    arm=arm.name,
                    run=str(relative),
                    signal=arm.signal,
                    filter_writes=arm.filtered,
                    demand=arm.demand,
                    rate_mib_s=io.get("rate_mib_s"),
                    burst_mib=io.get("burst_mib") if arm.capped else None,
                    prefill_us_per_block=cost,
                    **measured,
                    mean_ttft_us=mean(r.ttft_us for r in rows),
                    mean_wait_us=mean(r.scheduling_delay_us for r in rows),
                    early_wait_us=mean(r.scheduling_delay_us for r in rows[:quarter]),
                    late_wait_us=mean(r.scheduling_delay_us for r in rows[-quarter:]),
                    no_hint_count=len(no_hint),
                    no_hint_mean_us=mean(no_hint) if no_hint else None,
                    published_bytes=published,
                    duplicate_bytes=measured["store_bytes"]
                    - published
                    - io.get("rejected_bytes", 0),
                    demand_read_bytes=measured["read_bytes"] - measured["speculative_bytes"],
                    bandwidth_skips=report.prefetch.get("decisions", {}).get("bandwidth", 0),
                    **{
                        k: io.get(k, 0)
                        for k in (
                            "checked_bytes",
                            "skipped_bytes",
                            "fetch_decisions",
                            "recompute_decisions",
                            "rejected_bytes",
                            "demand_read_requests",
                            "size_mismatches",
                        )
                    },
                )
            )
    return records
