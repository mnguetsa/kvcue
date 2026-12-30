"""Plain terminal reports that also render as Markdown, using protocol 1 measurements."""

from dataclasses import dataclass
from functools import cached_property

from kvcue.contracts import Result, Trace
from kvcue.experiments.metrics import PrefixStats, percentile_rank, prefix_stats


def _heading(text: str, underline: str = "-") -> str:
    return f"{text}\n{underline * len(text)}"


def _percent(value: int, total: int) -> str:
    return f"{value / total:.2%}" if total else "n/a"


def _count(n: int, label: str) -> str:
    return f"{n:,} {label}" + ("" if n == 1 else "s")


def _ms(us: int | None) -> str:
    return f"{us / 1000:,.3f} ms" if us is not None else "n/a"


def _mib(size: int) -> str:
    return f"{size / 2**20:,.2f} MiB"


def _bar(value: int | None, scale: int) -> str:
    width = round(20 * value / scale) if value and scale else 0
    return ("█" * width or ("▏" if value else "")).ljust(20)


def _table(rows: list[tuple]) -> str:
    """Indent aligned columns so Markdown preserves their spacing."""
    widths = [max(len(str(v)) for v in column) for column in zip(*rows, strict=True)]
    return "\n".join(
        f"    {str(row[0]):<{widths[0]}}  "
        + "  ".join(str(v).rjust(w) for v, w in zip(row[1:], widths[1:], strict=True))
        for row in rows
    )


@dataclass
class Report:
    trace: Trace
    rows: list[Result]
    summary: dict

    @property
    def metrics(self) -> dict:
        return self.summary["metrics"]

    @cached_property
    def prefixes(self) -> PrefixStats:
        return prefix_stats(self.trace, self.rows)

    @property
    def shared(self) -> dict:
        return self.summary["backend"].get("shared", {})

    @property
    def prefetch(self) -> dict:
        return self.summary["backend"].get("prefetch", {})

    @property
    def routing(self) -> dict:
        return self.summary["backend"].get("routing", {})

    def storage_setup(self) -> str:
        s = self.shared
        policy = self.routing.get("name", "load-only")
        if not s:
            if policy != "load-only":
                return "Local KV with client hints" if self.prefetch else "Local KV only"
            return "C · local KV with client hints" if self.prefetch else "A · local KV only"
        label = "B + client hints" if self.prefetch else "B"
        if policy == "cache-aware":
            label = "D · KVCue" if self.prefetch else "B + cache-aware routing"
        elif policy != "load-only":
            label = "Shared KV with client hints" if self.prefetch else "Shared KV only on demand"
        if self.prefetch.get("mode"):
            label = {
                "transfer": "D2 · direct KV transfer",
                "adaptive": "D3 · adaptive KV transfer",
            }[self.prefetch["mode"]]
            if policy != "cache-aware":
                label = label.split(" · ", 1)[1]
            if self.prefetch.get("signal_source") == "server":
                label = "Server prediction · direct KV transfer"
            if "recompute_us_per_block" in self.prefetch:
                label += " with a prefill cost check"
        fault = f" · fault {s['fault']}" if s["fault"] != "none" else ""
        return (
            f"{label} · {s['host_mib']} MiB host/worker · "
            f"{s['shared_mib']} MiB shared ({s['device']}){fault}"
        )

    def setup(self) -> str:
        backend = self.summary["backend"]
        version = backend.get("version", "").split("+")[0]
        engine = backend.get("engine", {}).get("kind", "")
        parts = [f"{backend['name'].upper()} {version}".strip()]
        if engine:
            parts.append("vLLM" if engine == "vllm" else engine)
        if "workers" in backend:
            parts.append(_count(backend["workers"], "worker"))
        if "kv_bytes_per_device" in backend:
            parts.append(f"{backend['kv_bytes_per_device'] / 2**20:g} MiB KV/device")
        if "registry_overlay" in backend:
            parts.append(f"BLIS overlay {backend['registry_overlay']}")
        if self.routing:
            parts.append(f"routing {self.routing['name']}")
            if self.routing["kv_event_delay_us"]:
                parts.append(f"KV event delay {_ms(self.routing['kv_event_delay_us'])}")
        return " · ".join(parts)

    def render(self) -> str:
        m = self.metrics
        backend = self.summary["backend"]
        done, total = m["completed"], m["submitted"]
        lines = [
            _heading("KVCue experiment · simulated inference", "="),
            self.storage_setup(),
            f"{self.setup()} · seed {self.trace.seed} · protocol {self.summary['protocol']}",
        ]
        if "kv_blocks_per_worker" in backend and "block_tokens" in backend:
            blocks, size = backend["kv_blocks_per_worker"], backend["block_tokens"]
            lines += [
                f"{blocks:,} blocks × {size:,} tokens = {blocks * size:,} KV slots per worker"
            ]
        if self.routing:
            weights = self.routing["weights"]
            lines.append("Routing weights · " + " · ".join(f"{k} {v}" for k, v in weights.items()))
            if self.routing["explain"]:
                lines.append("Worker scores and actual placements are in raw/routing.jsonl.")
        lines += [
            "",
            f"{done:,}/{_count(total, 'request')} completed ({_percent(done, total)})"
            f" · {_count(m['preemptions'], 'preemption')}",
        ]
        if done < total:
            lines += ["", "Outcomes by status", ""]
            lines.extend(f"    {status}  {n:,}" for status, n in sorted(m["outcomes"].items()))
        if done:
            lines += self._latency()
            lines += self._workers()
            lines += self._reuse()
        else:
            lines += ["", "No completed requests. Latency and cache reuse are unavailable."]
        if self.shared:
            lines += self._storage()
        if io := self.summary["backend"].get("io_policy"):
            lines += [
                "",
                _heading("Shared I/O policy"),
                f"Write filtering {'on' if io['filter_writes'] else 'off'} · "
                f"{_mib(io['skipped_bytes'])} skipped before scheduling",
                f"Demand {io['demand']} · {io['fetch_decisions']} fetch decisions · "
                f"{io['recompute_decisions']} recompute decisions",
                f"Prefill estimate {io['prefill_us_per_block']} µs per block. "
                "See raw/policy.jsonl for decisions.",
            ]
            if io["rate_mib_s"] is not None:
                lines.append(
                    f"Speculative cap {io['rate_mib_s']} MiB/s · burst {io['burst_mib']} MiB · "
                    f"{_mib(io['speculative_bytes'])} charged"
                )
        if self.prefetch.get("mode"):
            p = self.prefetch
            lines += [
                "",
                _heading(
                    "Server predictions · direct reads"
                    if p.get("signal_source") == "server"
                    else "Client hints · direct reads"
                ),
                f"{p['signals']} signals · {p['admitted']} reservations · "
                f"{p['dispatched']} reads · {p['completed']} installed",
                "Outcomes   " + "   ".join(f"{k} {v}" for k, v in sorted(p["outcomes"].items())),
                f"Read {_mib(p['read_bytes'])} · {_mib(p['cross_client_bytes'])} cross-client "
                f"· {_mib(p['unmatched_read_bytes'])} without a local match",
                f"Installed {p['installed_tokens']:,} tokens · 0 speculative inference requests",
                "A match requires installation and full local block reuse on the target worker.",
                "See raw/hints.jsonl for decisions, candidate workers and transfer times.",
            ]
            if p["expected_lead_ms"] is not None:
                lines.append(f"Admission assumes {p['expected_lead_ms']} ms of notice.")
            if "recompute_us_per_block" in p:
                lines.append(
                    f"Prefill estimate {p['recompute_us_per_block']} µs per missing block."
                )
        elif self.prefetch:
            p = self.prefetch
            lines += [
                "",
                _heading("Client hints"),
                f"{_count(p['signals'], 'signal')} from {_count(p['clients'], 'client')} · "
                f"{p['admitted']} admitted · "
                f"{p['completed']}/{p['dispatched']} warm-ups completed",
                "    " + "   ".join(f"{k} {v}" for k, v in sorted(p["outcomes"].items())),
                "Completed warm-ups computed "
                f"{_count(p['computed_prompt_tokens'], 'prompt token')}, "
                f"reused {_count(p['external_tokens'], 'external token')} "
                f"and generated {_count(p['output_tokens'], 'token')}.",
                f"Warm-up reads   {_mib(p['read_bytes'])} · {_mib(p['cross_client_bytes'])} from "
                f"other clients · {_mib(p['unmatched_read_bytes'])} without a local match",
                f"Local matches after a cross-client read   {p.get('cross_client_matches', 0)}",
                "TTFT and request counts cover demand only. Storage jobs include warm-ups.",
                "A local match requires early completion and full local reuse on the same worker.",
            ]
        elif self.trace.hints:
            lines += ["", f"Client hints disabled · {len(self.trace.hints)} signals ignored"]
        if total <= 10:
            lines += [
                "",
                _heading("Requests in arrival order"),
                "Groups identify shared prefixes. Local and external counts are reused tokens.",
                "",
                self._requests(),
            ]
        return "\n".join(lines) + "\n"

    def _storage(self) -> list[str]:
        s = self.shared
        rows = [("Shared jobs", "Count", "Scheduled", "Accepted", "Total job time")]
        for op, accepted in (("read", "loaded_bytes"), ("store", "published_bytes")):
            rows.append(
                (
                    op.title(),
                    f"{s[op + '_jobs']:,}",
                    _mib(s[op + "_bytes"]),
                    _mib(s[accepted]),
                    _ms(s[op + "_job_us"]),
                )
            )
        return [
            "",
            _heading("Shared storage"),
            f"External reuse includes {s['host_tokens']:,} host tokens and "
            f"{s['disk_tokens']:,} shared tokens.",
            f"Peak occupancy reached {_mib(s['peak_bytes'])} of {s['shared_mib']} MiB "
            f"with {_count(s['evictions'], 'block eviction')}.",
            "",
            _table(rows),
            "",
            f"Cross-worker reads   {_count(s['cross_worker_reads'], 'job')} · "
            f"{_mib(s['cross_worker_bytes'])} from other workers",
            *(
                [f"Cross-client reads   {_mib(s['cross_client_bytes'])} from other clients"]
                if "cross_client_bytes" in s
                else []
            ),
            "",
            "Accepted writes count newly published blocks. Job times can overlap.",
            f"Rejected writes {s['rejected_stores']:,} · Missing reads {s['missing_reads']:,} "
            f"· Invalid reads {s['invalid_reads']:,}",
        ]

    def _workers(self) -> list[str]:
        done = self.metrics["completed"]
        counts = self.metrics["completed_by_worker"]
        lines = ["", _heading("Completed requests by worker"), ""]
        for worker, count in sorted(counts.items()):
            lines.append(
                f"    {worker:<12} {_bar(count, done)} {count:>8,} {_percent(count, done):>8}"
            )
        idle = self.summary["backend"].get("workers", len(counts)) - len(counts)
        if idle > 0:
            lines += ["", f"{_count(idle, 'worker')} completed no requests."]
        return lines

    def _latency(self) -> list[str]:
        done = self.metrics["completed"]
        times = self.metrics["ttft_us"]
        lines = ["", _heading("Time to first token (TTFT)"), ""]
        for p in (50, 95, 99):
            us = times[f"p{p}"]
            rank = percentile_rank(p, done)
            lines.append(
                f"    p{p}  {_bar(us, times['p99'])} {_ms(us):>14}   rank {rank:,} of {done:,}"
            )
        lines += ["", "Rank 1 is the shortest wait from request arrival to the first token."]
        if percentile_rank(95, done) == percentile_rank(99, done):
            lines.append("With this sample size, p95 and p99 both select the slowest request.")
        elif percentile_rank(99, done) == done:
            lines.append("With this sample size, p99 selects the slowest request.")

        return lines

    def _reuse(self) -> list[str]:
        m = self.metrics
        prompt, done = m["prompt_tokens"], m["completed"]
        stats = self.prefixes
        lines = [
            "",
            _heading("KV cache reuse"),
            f"{stats.hits:,}/{_count(done, 'completed request')} reused KV "
            f"({_percent(stats.hits, done)}).",
            f"Shares of {_count(prompt, 'prompt token')}",
            "",
        ]
        for label, key in [
            ("Local", "reused_local_tokens"),
            ("External", "reused_external_tokens"),
            ("Uncached", "uncached_prompt_tokens"),
        ]:
            count = m[key]
            lines.append(
                f"    {label:<12} {_bar(count, prompt)} {count:>8,} {_percent(count, prompt):>8}"
            )
        lines += [
            "",
            "Uncached tokens can include both new input and repeated work.",
            "",
            _heading("Repeated prefixes"),
        ]
        if not stats.repeats:
            return lines + ["No completed request repeated an earlier prefix."]
        lines += [
            f"Among requests with a repeated prefix, {stats.repeat_hits:,} of "
            f"{stats.repeats:,} reused KV.",
            "",
            f"    Possible cross-worker misses   {stats.candidates:,}",
        ]
        if stats.example:
            prior, miss = stats.example
            group = self.trace.requests[miss.request_id].prefix_group
            lines += [
                "",
                "Another worker finished a matching request before each of these misses.",
                f"Here is one example from prefix group {group}.",
                "",
                f"    Request {prior.request_id} finished on {prior.worker}.",
                f"    Request {miss.request_id} arrived later on {miss.worker} and reused no KV.",
                "",
                "The trace cannot confirm whether those blocks were still cached.",
            ]
        return lines

    def _requests(self) -> str:
        clients = any(r.client_id != "chat" for r in self.trace.requests)
        rows = [
            (
                "ID",
                *(("Client",) if clients else ()),
                "Group",
                "Worker",
                "Prompt",
                "Local",
                "External",
                "TTFT",
                "Status",
            )
        ]
        for req, row in zip(self.trace.requests, self.rows, strict=True):
            ok = row.status == "completed"
            rows.append(
                (
                    row.request_id,
                    *((req.client_id,) if clients else ()),
                    req.prefix_group if req.prefix_tokens else "–",
                    row.worker or "–",
                    req.prompt_tokens,
                    row.local_tokens if ok else "–",
                    row.external_tokens if ok else "–",
                    _ms(row.ttft_us if ok else None),
                    row.status,
                )
            )
        return _table(rows)


def compare(first: Report, second: Report, first_name: str, second_name: str) -> str:
    """Pair runs by their full workload. Do not infer the cause of an observed change."""
    if first.trace != second.trace:
        raise ValueError("different traces. Replay the first run's trace.json for comparison.")
    a, b = first.metrics, second.metrics
    lines = [
        _heading("KVCue comparison · simulated inference", "="),
        f"Same trace · seed {first.trace.seed} · {_count(a['submitted'], 'request')} per run",
        "",
        f"    Reference   {first_name}",
        f"                {first.setup()}",
        f"                {first.storage_setup()}",
        f"    Comparison  {second_name}",
        f"                {second.setup()}",
        f"                {second.storage_setup()}",
        "",
    ]
    rows = [("Measure", "Reference", "Comparison", "Change")]
    for label, x, y in [
        ("Completed", a["completed"], b["completed"]),
        ("Requests with reuse", first.prefixes.hits, second.prefixes.hits),
        ("Local tokens reused", a["reused_local_tokens"], b["reused_local_tokens"]),
        ("External tokens reused", a["reused_external_tokens"], b["reused_external_tokens"]),
        ("Uncached tokens", a["uncached_prompt_tokens"], b["uncached_prompt_tokens"]),
        ("Possible cross-worker misses", first.prefixes.candidates, second.prefixes.candidates),
        ("Preemptions", a["preemptions"], b["preemptions"]),
    ]:
        rows.append((label, f"{x:,}", f"{y:,}", f"{y - x:+,}"))
    if first.shared or second.shared:
        for label, key in [
            ("Host tokens reused", "host_tokens"),
            ("Shared tokens reused", "disk_tokens"),
            ("Cross-worker read jobs", "cross_worker_reads"),
            ("Shared read bytes", "read_bytes"),
            ("Shared write bytes", "store_bytes"),
            ("Shared block evictions", "evictions"),
        ]:
            x, y = first.shared.get(key, 0), second.shared.get(key, 0)
            rows.append((label, f"{x:,}", f"{y:,}", f"{y - x:+,}"))
    if first.prefetch or second.prefetch:
        direct = first.prefetch.get("mode") or second.prefetch.get("mode")
        kind = "Speculative" if direct else "Warm-up"
        for label, key in [
            ("Preparations dispatched" if direct else "Warm-ups dispatched", "dispatched"),
            (f"{kind} prompt tokens computed", "computed_prompt_tokens"),
            (f"{kind} read bytes", "read_bytes"),
            (f"{kind} cross-client bytes", "cross_client_bytes"),
            (f"Unmatched {kind.lower()} read bytes", "unmatched_read_bytes"),
        ]:
            x, y = first.prefetch.get(key, 0), second.prefetch.get(key, 0)
            rows.append((label, f"{x:,}", f"{y:,}", f"{y - x:+,}"))
    for label, x, y, denominator in [
        ("Request hit rate", first.prefixes.hits, second.prefixes.hits, "completed"),
        (
            "Token reuse rate",
            a["prompt_tokens"] - a["uncached_prompt_tokens"],
            b["prompt_tokens"] - b["uncached_prompt_tokens"],
            "prompt_tokens",
        ),
    ]:
        left, right = a[denominator], b[denominator]
        change = f"{100 * (y / right - x / left):+.2f} pp" if left and right else "n/a"
        rows.append((label, _percent(x, left), _percent(y, right), change))
    lines.append(_table(rows))
    lines += ["", "Rate changes use percentage points (pp)."]
    if first.routing or second.routing:
        paired = [
            (x, y)
            for x, y in zip(first.rows, second.rows, strict=True)
            if x.status == y.status == "completed"
        ]
        moved = sum(x.worker != y.worker for x, y in paired)
        lines.append(f"{moved:,}/{len(paired):,} requests completed in both runs changed worker.")
        if first.prefetch and second.prefetch:
            for key, label in (
                ("local_match", "Local matches after preparation"),
                ("other_worker", "Demand went to a different worker after preparation"),
            ):
                before, after = (r.prefetch["outcomes"].get(key, 0) for r in (first, second))
                lines.append(f"{label} · {before:,} → {after:,}")
    if a["completed"] < a["submitted"] or b["completed"] < b["submitted"]:
        lines += ["", "Some requests did not complete. Check outcomes before comparing latency."]
    lines += ["", _heading("Time to first token · completed requests"), ""]
    scale = max(a["ttft_us"]["p99"] or 0, b["ttft_us"]["p99"] or 0)
    for p in ("p50", "p95", "p99"):
        x, y = a["ttft_us"][p], b["ttft_us"][p]
        delta = f"{(y - x) / 1000:+.3f} ms" if x is not None and y is not None else "n/a"
        lines += [
            f"    {p}  Reference   {_bar(x, scale)} {_ms(x):>14}",
            f"         Comparison  {_bar(y, scale)} {_ms(y):>14}  {delta}",
            "",
        ]
    lines += [
        "Changes are comparison minus reference. Positive TTFT changes mean longer waits.",
        "Earlier completions on other workers cannot prove cache availability.",
    ]
    return "\n".join(lines) + "\n"
