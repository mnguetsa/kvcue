"""BLIS v4 trace and result translation. No simulator types leave this module."""

import csv
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from kvcue.adapters.blis_policy import POLICY_VERSION, PolicyBridge
from kvcue.adapters.blis_routing import POLICIES, Routing, explain_routes
from kvcue.adapters.blis_storage import BRIDGE, SharedConfig, StorageBridge
from kvcue.adapters.blis_transfer import TRANSFER_VERSION, TransferBridge
from kvcue.contracts import Measurement, Result, Trace
from kvcue.gateway.io_policy import IOPolicy
from kvcue.gateway.observations import ReadStats, observe
from kvcue.gateway.signals import Gateway, Limits, Warmup, replay

REVISION = "e87bb7095c704e83b456f514bf3972ba26e976df"
FIELDS = (
    "request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,"
    "prefix_length,streaming,input_tokens,output_tokens,text_tokens,image_tokens,"
    "audio_tokens,video_tokens,reason_ratio,model,deadline_us,arrival_time_us,"
    "first_chunk_time_us,last_chunk_time_us,status"
).split(",")


def encode_trace(
    trace: Trace,
    directory: Path,
    *,
    shared: bool = False,
    jobs: dict[int, Warmup] | None = None,
    affinity_clients: tuple[str, ...] = (),
) -> None:
    # BLIS treats "generated" as a record of the original deployment, with no tiers.
    # "converted" lets the scenario specify offload for a portable demand-only trace.
    mode = "converted" if shared else "generated"
    header = (
        f"trace_version: 4\ntime_unit: microseconds\nmode: {mode}\nworkload_seed: {trace.seed}\n"
    )
    (directory / "trace.yaml").write_text(header, encoding="utf-8")
    with (directory / "trace.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        # BLIS seeds each synthetic suffix by request ID. Never renumber demand.
        records = [
            (r.arrival_us, i, r, r.arrival_us + 60_000_000) for i, r in enumerate(trace.requests)
        ]
        records.extend(
            (j.request.arrival_us, i, j.request, j.deadline_us) for i, j in (jobs or {}).items()
        )
        rounds = dict.fromkeys(affinity_clients, 0)
        for _, i, req, deadline in sorted(records):
            session = req.client_id if req.client_id in rounds and i < len(trace.requests) else ""
            turn = rounds.get(session, 0)
            if session:
                # BLIS derives a session's synthetic suffix from its round index.
                rounds[session] += 1
            # BLIS adds prefix_length to input_tokens when reconstructing a prompt.
            writer.writerow(
                dict(
                    request_id=i,
                    client_id=req.client_id,
                    tenant_id="public",
                    session_id=session,
                    round_index=turn,
                    prefix_group=trace.prefix_label(req) if req.prefix_tokens else "",
                    prefix_length=req.prefix_tokens,
                    streaming="true",
                    input_tokens=req.suffix_tokens,
                    output_tokens=req.output_tokens,
                    text_tokens=0,
                    image_tokens=0,
                    audio_tokens=0,
                    video_tokens=0,
                    reason_ratio=0,
                    deadline_us=deadline,
                    arrival_time_us=req.arrival_us,
                    first_chunk_time_us=0,
                    last_chunk_time_us=0,
                    status="ok",
                )
            )


def decode_result(data: dict, version: str, workers: int) -> Measurement:
    if data.get("schema_version") != 4 or data.get("kind") != "Result":
        raise ValueError("expected a BLIS v4 Result")
    rows = [
        Result(
            request_id=int(row["id"].removeprefix("request_")),
            arrival_us=row["arrival_us"],
            worker=row.get("instance"),
            status=row["fate"],
            ttft_us=row.get("ttft_us"),
            scheduling_delay_us=row.get("scheduling_delay_us"),
            e2e_us=row.get("e2e_us"),
            prompt_tokens=row["prompt_tokens"],
            local_tokens=row.get("cached_local_tokens", 0),
            external_tokens=row.get("cached_external_tokens", 0),
            preemptions=row.get("preemptions", 0),
        )
        for row in data["request_rows"]
    ]
    memory = data["reports"]["kernel"]["colocated"]["memory"]
    return Measurement(
        rows,
        {
            "name": "blis",
            "version": version,
            "workers": workers,
            "engine": data["engine"],
            "kv_blocks_per_worker": memory["kv_blocks"],
            "block_tokens": memory["block_size_tokens"],
            "kv_bytes_per_device": memory["per_gpu"]["kv_pool_bytes"],
        },
    )


def _separate_work(
    trace: Trace,
    gateway: Gateway,
    jobs: dict[int, Warmup],
    measurement: Measurement,
    bridge: StorageBridge | None,
    data: dict,
    directory: Path,
) -> Measurement:
    """Reconcile the extra BLIS requests before calculating demand percentiles."""
    by_id = {r.request_id: r for r in measurement.rows}
    expected = len(trace.requests) + len(jobs)
    if len(measurement.rows) != expected or set(by_id) != set(range(expected)):
        raise ValueError("BLIS lost or duplicated a warm-up or demand request")
    native = {r["id"]: r for r in data["request_rows"]}
    reads = {}
    work = {}
    for i, job in jobs.items():
        row = by_id.pop(i)
        if row.arrival_us != job.request.arrival_us or (
            row.status == "completed"
            and (
                row.e2e_us is None
                or row.prompt_tokens != job.request.prompt_tokens
                or not row.worker
                or not 0 <= row.external_tokens + row.local_tokens <= row.prompt_tokens
            )
        ):
            raise ValueError("invalid warm-up measurement")
        work[i] = row
        if bridge:
            key = f"request_{i}"
            sources = native[key].get("cached_tokens_by_source", {})
            reads[i] = ReadStats(
                bridge.read_bytes[key], bridge.cross_client_bytes[key], sources.get("disk", 0)
            )
    rows = list(by_id.values())
    stats, events = observe(trace, gateway, rows, work, reads)
    with (directory / "hints.jsonl").open("w", encoding="utf-8") as stream:
        for event in events:
            print(json.dumps(event), file=stream)
    return Measurement(rows, {**measurement.metadata, "prefetch": stats})


@dataclass(frozen=True)
class BlisBackend:
    binary: Path
    config: Path
    workers: int
    shared: SharedConfig | None = None
    registry_overlay: Path | None = None
    prefetch: bool = False
    routing: Routing = Routing()
    preparation: str = "warmup"
    expected_lead_ms: int = 100
    limits: Limits = Limits()
    recompute_us_per_block: int | None = None
    server_predictions: bool = False
    io_policy: IOPolicy | None = None

    def __post_init__(self):
        if self.preparation not in ("warmup", "transfer", "adaptive"):
            raise ValueError("unknown preparation mode")
        if self.preparation != "warmup" and not (self.prefetch and self.shared):
            raise ValueError("direct transfers require --shared and --prefetch")
        if self.expected_lead_ms < 0:
            raise ValueError("expected lead time must be nonnegative")
        if self.recompute_us_per_block is not None and (
            self.preparation != "transfer" or self.recompute_us_per_block < 0
        ):
            raise ValueError("prefill estimates require direct reads and nonnegative time")
        if self.server_predictions and self.preparation != "transfer":
            raise ValueError("the server predictor requires direct reads")
        if self.io_policy and (
            not self.shared
            or self.shared.fault != "none"
            or (self.prefetch and self.preparation != "transfer")
        ):
            raise ValueError(
                "I/O policies require healthy shared storage and optional direct reads"
            )

    def run(self, trace: Trace, directory: Path) -> Measurement:
        if not self.binary.is_file():
            if self.preparation != "warmup":
                raise ValueError("Transfer BLIS missing. Run 'make setup-transfer'.")
            if self.shared:
                raise ValueError(
                    "Shared BLIS missing. Run 'make setup-shared' or set KVCUE_BLIS_SHARED."
                )
            raise ValueError("BLIS missing. Run 'make setup-blis' or set --blis to a built binary.")
        if self.workers < 1:
            raise ValueError("workers must be positive")
        binary = self.binary.resolve()
        info = subprocess.check_output([binary, "version", "--json"], text=True, timeout=30)
        version = json.loads(info)["inference_sim"]
        if REVISION not in version:
            raise ValueError(f"expected BLIS v0.26.3 at {REVISION[:8]}, got {version}")
        (directory / "version.json").write_text(info, encoding="utf-8")
        for filename in ("scenario.yaml", "load-only.yaml"):
            shutil.copyfile(self.config / filename, directory / filename)
        gateway = replay(trace, self.limits) if self.prefetch else None
        jobs = (
            gateway.warmups(len(trace.requests)) if gateway and self.preparation == "warmup" else {}
        )
        transfer_end = 0
        bridge = None
        if self.shared:
            marker = subprocess.check_output(
                [binary, "version", "--json"],
                env={**os.environ, "KVCUE_BRIDGE_INFO": "1"},
                text=True,
                timeout=30,
            )
            if marker.strip() != BRIDGE:
                raise ValueError("BLIS lacks bounded storage support. Run 'make setup-shared'.")
            self.shared.prepare(directory)
            clients = {}
            if trace.hints or any(r.client_id != "chat" for r in trace.requests):
                clients = {f"request_{i}": r.client_id for i, r in enumerate(trace.requests)}
                clients.update({f"request_{i}": j.request.client_id for i, j in jobs.items()})
            if gateway and self.preparation != "warmup":
                marker = subprocess.check_output(
                    [binary, "version", "--json"],
                    env={**os.environ, "KVCUE_TRANSFER_INFO": "1"},
                    text=True,
                    timeout=30,
                )
                if marker.strip() != TRANSFER_VERSION:
                    raise ValueError(
                        "BLIS lacks ordered KV transfer events. Run 'make setup-transfer'."
                    )
                bridge = TransferBridge(
                    self.shared,
                    clients,
                    gateway,
                    self.preparation,
                    POLICIES[self.routing.name],
                    self.expected_lead_ms,
                    self.recompute_us_per_block,
                )
                transfer_end = bridge.prepare(directory)
            else:
                bridge = StorageBridge(self.shared, clients)
            if self.io_policy:
                marker = subprocess.check_output(
                    [binary, "version", "--json"],
                    env={**os.environ, "KVCUE_POLICY_INFO": "1"},
                    text=True,
                    timeout=30,
                )
                if marker.strip() != POLICY_VERSION:
                    raise ValueError("BLIS lacks policy callbacks. Run 'make setup-policy'.")
                bridge.policy = PolicyBridge(self.io_policy)
        scenario = self.routing.prepare(
            self.config, directory, "shared.yaml" if bridge else "scenario.yaml"
        )
        encode_trace(
            trace,
            directory,
            shared=bridge is not None,
            jobs=jobs,
            affinity_clients=self.routing.affinity_clients,
        )
        last_arrival = max(
            [
                trace.requests[-1].arrival_us,
                transfer_end,
                *(j.request.arrival_us for j in jobs.values()),
            ]
        )
        # Allow the last arrival its full deadline and extra time to drain.
        command = [
            binary,
            "replay",
            "--scenarios",
            ".",
            "--scenario",
            scenario,
            "--trace-header",
            "trace.yaml",
            "--trace-data",
            "trace.csv",
            "--seed",
            str(trace.seed),
            "--num-instances",
            str(self.workers),
            "--horizon",
            str(last_arrival + 120_000_000),
            *self.routing.flags(),
        ]
        if self.registry_overlay:
            shutil.copytree(self.registry_overlay, directory / "overlay")
            command.extend(["--registry-overlay", "overlay"])
        result = directory / "result.json"
        log = directory / "blis.log"
        with result.open("w") as output, log.open("w") as errors:
            if bridge:
                status = bridge.replay(command, directory, output, errors)
            else:
                status = subprocess.run(
                    command, cwd=directory, stdout=output, stderr=errors
                ).returncode
        if status:
            raise ValueError(f"BLIS replay failed: {log.read_text()[-800:]}")
        try:
            data = json.loads(result.read_text())
            measurement = decode_result(data, version, self.workers)
            measurement.metadata["routing"] = self.routing.summary(scenario)
            if self.routing.explain:
                explain_routes(directory, self.routing, measurement.rows, len(trace.requests))
            if self.registry_overlay:
                measurement.metadata["registry_overlay"] = self.registry_overlay.name
            if bridge:
                measurement.metadata["shared"] = bridge.summary(
                    data, {f"request_{i}" for i in jobs}
                )
            if isinstance(bridge, TransferBridge):
                measurement.metadata["prefetch"] = bridge.finish(trace, measurement.rows, directory)
                if self.server_predictions:
                    measurement.metadata["prefetch"]["signal_source"] = "server"
            elif gateway:
                return _separate_work(trace, gateway, jobs, measurement, bridge, data, directory)
            if bridge and bridge.policy:
                spent = measurement.metadata.get("prefetch", {}).get("read_bytes", 0)
                measurement.metadata["io_policy"] = bridge.policy.finish(directory, spent)
            return measurement
        except (KeyError, TypeError) as exc:
            raise ValueError(f"unexpected BLIS result in {result}: {exc}") from exc
