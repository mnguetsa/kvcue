"""Build pinned BLIS for local inference, shared storage or direct transfers."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from kvcue.adapters.blis import REVISION
from kvcue.adapters.blis_policy import POLICY_VERSION
from kvcue.adapters.blis_storage import BRIDGE
from kvcue.adapters.blis_transfer import TRANSFER_VERSION

URL = "https://github.com/inference-sim/inference-sim.git"
TAG = "v0.26.3"


def verify(path: Path, shared: bool, transfer: bool = False, policy: bool = False) -> None:
    version = json.loads(subprocess.check_output([path, "version", "--json"]))["inference_sim"]
    if REVISION not in version:
        raise SystemExit(f"BLIS at {path} is {version}. Expected {TAG} at {REVISION}.")
    if shared:
        info = subprocess.check_output(
            [path, "version", "--json"], env={**os.environ, "KVCUE_BRIDGE_INFO": "1"}, text=True
        )
        if info.strip() != BRIDGE:
            raise SystemExit(f"{path} lacks the KVCue storage bridge.")
    if transfer:
        info = subprocess.check_output(
            [path, "version", "--json"], env={**os.environ, "KVCUE_TRANSFER_INFO": "1"}, text=True
        )
        if info.strip() != TRANSFER_VERSION:
            raise SystemExit(f"{path} lacks the KVCue direct transfer extension.")
    if policy:
        info = subprocess.check_output(
            [path, "version", "--json"], env={**os.environ, "KVCUE_POLICY_INFO": "1"}, text=True
        )
        if info.strip() != POLICY_VERSION:
            raise SystemExit(f"{path} lacks the KVCue I/O policy extension.")
    print(
        f"Verified BLIS {version}"
        + (f" with {BRIDGE}" if shared else "")
        + (f" and {TRANSFER_VERSION}" if transfer else "")
        + (f" and {POLICY_VERSION}" if policy else "")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", action="store_true", help="build the variant B storage bridge")
    parser.add_argument("--transfer", action="store_true", help="build direct KV transfers")
    parser.add_argument("--policy", action="store_true", help="build I/O policy callbacks")
    args = parser.parse_args()
    args.transfer |= args.policy
    shared = args.shared or args.transfer
    tools = Path(".tools").resolve()
    tools.mkdir(exist_ok=True)
    target = tools / ("blis-transfer" if args.transfer else "blis-shared" if shared else "blis")
    if args.policy:
        target = tools / "blis-policy"
    if target.exists():
        previous = (
            args.transfer
            and subprocess.check_output(
                [target, "version", "--json"],
                env={**os.environ, "KVCUE_TRANSFER_INFO": "1"},
                text=True,
            ).strip()
            == "kvcue-transfer-v1"
        )
        old_policy = (
            args.policy
            and subprocess.check_output(
                [target, "version", "--json"],
                env={**os.environ, "KVCUE_POLICY_INFO": "1"},
                text=True,
            ).strip()
            == "kvcue-policy-v1"
        )
        verify(target, shared, args.transfer and not previous, args.policy and not old_policy)
        if not previous and not old_policy:
            return
        print(f"Upgrading extension to {POLICY_VERSION if args.policy else TRANSFER_VERSION}")
    go = shutil.which(os.environ.get("GO", "go"))
    if not go:
        raise SystemExit("Install Go 1.27.4 to build BLIS or supply the matching executable.")
    with TemporaryDirectory(dir=tools) as work:
        source = Path(work) / "source"
        binary = Path(work) / target.name
        subprocess.run(["git", "clone", "--depth", "1", "--branch", TAG, URL, source], check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True)
        if head.strip() != REVISION:
            raise SystemExit("Unexpected BLIS revision. Refusing to build.")
        if shared:
            patch = Path(__file__).resolve().parent / "blis" / "storage.patch"
            subprocess.run(["git", "apply", patch], cwd=source, check=True)
            if args.transfer:
                subprocess.run(
                    ["git", "apply", patch.with_name("transfer.patch")], cwd=source, check=True
                )
                packages = ["./engines/vllm/core/kv"]
                if args.policy:
                    subprocess.run(
                        ["git", "apply", patch.with_name("policy.patch")], cwd=source, check=True
                    )
                    packages.extend(
                        [
                            "./engines/vllm/core/connector/tiering",
                            "./engines/vllm/core/sched",
                            "./sim/cluster",
                        ]
                    )
                subprocess.run(
                    [go, "test", "-trimpath", "-mod=readonly", *packages, "-run", "TestKVCue"],
                    cwd=source,
                    check=True,
                )
        subprocess.run(
            [go, "build", "-mod=readonly", "-trimpath", "-p", "4", "-o", binary, "."],
            cwd=source,
            check=True,
        )
        verify(binary, shared, args.transfer, args.policy)
        binary.replace(target)


if __name__ == "__main__":
    main()
