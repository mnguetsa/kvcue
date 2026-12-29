"""Build either the pinned baseline or the separate BLIS storage integration."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from kvcue.adapters.blis import REVISION
from kvcue.adapters.blis_storage import BRIDGE

URL = "https://github.com/inference-sim/inference-sim.git"
TAG = "v0.26.3"


def verify(path: Path, shared: bool) -> None:
    version = json.loads(subprocess.check_output([path, "version", "--json"]))["inference_sim"]
    if REVISION not in version:
        raise SystemExit(f"BLIS at {path} is {version}. Expected {TAG} at {REVISION}.")
    if shared:
        info = subprocess.check_output(
            [path, "version", "--json"], env={**os.environ, "KVCUE_BRIDGE_INFO": "1"}, text=True
        )
        if info.strip() != BRIDGE:
            raise SystemExit(f"{path} lacks the KVCue storage bridge.")
    print(f"Verified BLIS {version}" + (f" with {BRIDGE}" if shared else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", action="store_true", help="build the variant B storage bridge")
    shared = parser.parse_args().shared
    tools = Path(".tools").resolve()
    tools.mkdir(exist_ok=True)
    target = tools / ("blis-shared" if shared else "blis")
    if target.exists():
        verify(target, shared)
        return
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
        subprocess.run(
            [go, "build", "-mod=readonly", "-trimpath", "-p", "4", "-o", binary, "."],
            cwd=source,
            check=True,
        )
        verify(binary, shared)
        binary.replace(target)


if __name__ == "__main__":
    main()
