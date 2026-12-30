"""Variant B. BLIS owns virtual time and transfers. Python owns shared residency."""

import json
import os
import socket
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from kvcue.adapters.blis_policy import PolicyBridge
from kvcue.cache.shared import Key, SharedCache

MIB = 1024**2
DEVICES = ("nvme_gen4", "nvme_gen3", "sata_ssd")
FAULTS = ("none", "offline", "corrupt")
BRIDGE = "kvcue-storage-v2"


@dataclass(frozen=True)
class SharedConfig:
    shared_mib: int = 512
    host_mib: int = 128
    device: str = "nvme_gen4"
    fault: str = "none"

    def __post_init__(self):
        if min(self.shared_mib, self.host_mib) <= 0:
            raise ValueError("shared and host budgets must be positive MiB")
        if self.device not in DEVICES or self.fault not in FAULTS:
            raise ValueError("unknown shared device or fault")

    def prepare(self, directory: Path) -> None:
        # Retain the exact A input so --config can point to either variant's raw directory.
        original = (directory / "scenario.yaml").read_text(encoding="utf-8")
        if original.count("\ncluster:") != 1 or "\noffload:" in original:
            raise ValueError("expected the local BLIS scenario with no existing offload tiers")
        scenario = original.replace("\ncluster:", "\n  - cost-model-offload-tiers\ncluster:")
        scenario += f"""
offload:
  connector: OffloadingConnector
  spec: TieringOffloadingSpec
  tiers:
    - {{tier: cpu_dram, bytes: {self.host_mib * MIB}}}
    - {{tier: {self.device}, bytes: {self.shared_mib * MIB}}}
"""
        (directory / "shared.yaml").write_text(scenario, encoding="utf-8")
        (directory / "shared.json").write_text(json.dumps(asdict(self), indent=2) + "\n")


class StorageBridge:
    """Process each storage event synchronously in BLIS event order."""

    def __init__(self, config: SharedConfig, clients: dict[str, str] | None = None):
        self.clients = clients or {}
        self.read_bytes = Counter()
        self.cross_client_bytes = Counter()
        self.config = config
        self.policy: PolicyBridge | None = None
        self.cache = SharedCache(config.shared_mib * MIB)
        self.block_bytes = None
        self.counts = dict.fromkeys(
            (
                "lookups",
                "read_jobs",
                "store_jobs",
                "read_bytes",
                "store_bytes",
                "loaded_bytes",
                "published_bytes",
                "cross_worker_bytes",
                "cross_worker_reads",
                "read_job_us",
                "store_job_us",
                "rejected_stores",
                "missing_reads",
                "invalid_reads",
            ),
            0,
        )

    def handle(self, msg: dict) -> tuple[dict, dict | None]:
        if self.policy and msg["op"] in ("write_check", "demand"):
            return self.policy.handle(msg, self.cache), None
        keys = [Key(msg["model"], msg["root"], path) for path in msg["keys"] or ()]
        op, worker, size = msg["op"], msg["worker"], msg["block_bytes"]
        counts, cache = self.counts, self.cache
        if self.block_bytes is None:
            self.block_bytes = size
        if size != self.block_bytes:
            raise ValueError("the shared fixture requires one uniform KV block layout")
        online = self.config.fault != "offline"
        if op == "lookup":
            counts["lookups"] += len(keys)
            return {"present": [online and cache.contains(k) for k in keys]}, None
        if op not in ("read", "store") or not worker or size <= 0:
            raise ValueError("invalid BLIS storage job")
        elapsed = msg["now_us"] - msg["submitted_us"]
        if elapsed < 0 or msg["chunks"] < len(keys):
            raise ValueError("invalid BLIS transfer timing or size")
        # The simulator charges the submitted job even if materialization later fails.
        volume = msg["chunks"] * size
        counts[op + "_jobs"] += 1
        counts[op + "_bytes"] += volume
        counts[op + "_job_us"] += elapsed
        event = {k: v for k, v in msg.items() if k != "keys"}
        request = msg.get("request")
        client = self.clients.get(request)
        if self.clients:
            event["client_id"] = client
        if op == "store":
            added = cache.publish(keys, size, worker, client) if online else None
            accepted = len(keys) if added is not None else 0
            counts["rejected_stores"] += int(added is None)
            counts["published_bytes"] += added or 0
            event["status"] = "ok" if added is not None else "rejected"
            reply = {"accepted": accepted, "written": (added or 0) // size}
        else:
            blocks, status = cache.read(keys, size, corrupt=self.config.fault == "corrupt")
            self.read_bytes[request] += volume
            if self.clients:
                writers = Counter(b.client_id for b in blocks if b.client_id is not None)
                event["source_clients"] = dict(writers)
                if client:
                    self.cross_client_bytes[request] += (writers.total() - writers[client]) * size
            sources = Counter(block.writer for block in blocks)
            remote = len(blocks) - sources[worker]
            counts["loaded_bytes"] += len(blocks) * size
            counts["cross_worker_bytes"] += remote * size
            counts["cross_worker_reads"] += int(remote > 0)
            if status != "ok":
                counts[status + "_reads"] += 1
            event.update(status=status, source_blocks=dict(sources))
            reply = {"accepted": len(blocks)}
        event.update(reply, resident_bytes=cache.used, evictions=cache.evictions)
        return reply, event

    def replay(self, command, directory, output, errors) -> int:
        # An inherited socket keeps the hook private to this process pair. No network service.
        parent, child = socket.socketpair()
        with parent, child, (directory / "storage.jsonl").open("w", encoding="utf-8") as events:
            fd = child.fileno()
            env = {**os.environ, "KVCUE_STORAGE_FD": str(fd)}
            env["KVCUE_POLICY"] = "1" if self.policy else "0"
            env["KVCUE_FILTER"] = "1" if self.policy and self.policy.config.filter_writes else "0"
            env.pop("KVCUE_TRANSFERS", None)
            if (directory / "transfers.json").is_file():
                env["KVCUE_TRANSFERS"] = "transfers.json"
            with subprocess.Popen(
                command,
                cwd=directory,
                stdout=output,
                stderr=errors,
                pass_fds=(fd,),
                env=env,
            ) as process:
                child.close()
                try:
                    with parent.makefile("rb") as stream:
                        for line in stream:
                            reply, event = self.handle(json.loads(line))
                            if event is not None:
                                print(json.dumps(event), file=events)
                            parent.sendall((json.dumps(reply) + "\n").encode())
                except BaseException:
                    process.kill()
                    raise
                return process.wait()

    def summary(self, data: dict, speculative: set[str] | None = None) -> dict:
        memory = data["reports"]["kernel"]["colocated"]["memory"]
        expected = memory["kv_bytes_per_block"] * memory["gpus_per_replica"]
        # A trace with no full blocks can legitimately produce no storage callbacks.
        if self.block_bytes is not None and self.block_bytes != expected:
            raise ValueError("shared KV block size differs from the simulated transfer size")
        sources = Counter()
        for row in data["request_rows"]:
            if row["fate"] != "completed" or (speculative and row["id"] in speculative):
                continue
            by_source = row.get("cached_tokens_by_source", {})
            if by_source.get("host", 0) + by_source.get("disk", 0) != row.get(
                "cached_external_tokens", 0
            ):
                raise ValueError("unattributed external KV tokens in shared replay")
            sources.update(by_source)
        if sources["disk"] and not self.counts["loaded_bytes"]:
            raise ValueError("shared token hits without a successful shared read")
        return {
            "bridge": BRIDGE,
            "block_bytes": expected,
            **asdict(self.config),
            **self.counts,
            **({"cross_client_bytes": self.cross_client_bytes.total()} if self.clients else {}),
            "peak_bytes": self.cache.peak,
            "resident_bytes": self.cache.used,
            "evictions": self.cache.evictions,
            "host_tokens": sources["host"],
            "disk_tokens": sources["disk"],
        }
