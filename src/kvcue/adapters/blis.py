"""BLIS v4 trace and result translation. No simulator types leave this module."""

import csv
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from kvcue.adapters.blis_storage import BRIDGE, SharedConfig, StorageBridge
from kvcue.contracts import Measurement, Result, Trace

REVISION = "e87bb7095c704e83b456f514bf3972ba26e976df"
FIELDS = (
    "request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,"
    "prefix_length,streaming,input_tokens,output_tokens,text_tokens,image_tokens,"
    "audio_tokens,video_tokens,reason_ratio,model,deadline_us,arrival_time_us,"
    "first_chunk_time_us,last_chunk_time_us,status"
).split(",")


def encode_trace(trace: Trace, directory: Path, *, shared: bool = False) -> None:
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
        for i, req in enumerate(trace.requests):
            # BLIS adds prefix_length to input_tokens when reconstructing a prompt.
            writer.writerow(
                dict(
                    request_id=i,
                    client_id="chat",
                    tenant_id="public",
                    round_index=0,
                    prefix_group=f"p{req.prefix_group}" if req.prefix_tokens else "",
                    prefix_length=req.prefix_tokens,
                    streaming="true",
                    input_tokens=req.suffix_tokens,
                    output_tokens=req.output_tokens,
                    text_tokens=0,
                    image_tokens=0,
                    audio_tokens=0,
                    video_tokens=0,
                    reason_ratio=0,
                    deadline_us=req.arrival_us + 60_000_000,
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


@dataclass(frozen=True)
class BlisBackend:
    binary: Path
    config: Path
    workers: int
    shared: SharedConfig | None = None
    registry_overlay: Path | None = None

    def run(self, trace: Trace, directory: Path) -> Measurement:
        if not self.binary.is_file():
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
            bridge = StorageBridge(self.shared)
        encode_trace(trace, directory, shared=bridge is not None)
        # Allow the last arrival its full deadline and extra time to drain.
        command = [
            binary,
            "replay",
            "--scenarios",
            ".",
            "--scenario",
            "shared.yaml" if bridge else "scenario.yaml",
            "--trace-header",
            "trace.yaml",
            "--trace-data",
            "trace.csv",
            "--seed",
            str(trace.seed),
            "--num-instances",
            str(self.workers),
            "--horizon",
            str(trace.requests[-1].arrival_us + 120_000_000),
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
            if self.registry_overlay:
                measurement.metadata["registry_overlay"] = self.registry_overlay.name
            if bridge:
                measurement.metadata["shared"] = bridge.summary(data)
            return measurement
        except (KeyError, TypeError) as exc:
            raise ValueError(f"unexpected BLIS result in {result}: {exc}") from exc
