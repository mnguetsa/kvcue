"""Build the pinned external simulator for 'make setup-blis'."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from kvcue.adapters.blis import REVISION

URL = "https://github.com/inference-sim/inference-sim.git"
TAG = "v0.26.3"


def verify(path: Path) -> None:
    version = json.loads(subprocess.check_output([path, "version", "--json"]))["inference_sim"]
    if REVISION not in version:
        raise SystemExit(f"BLIS at {path} is {version}. Expected {TAG} at {REVISION}.")
    print(f"Verified BLIS {version}")


def main() -> None:
    tools = Path(".tools").resolve()
    tools.mkdir(exist_ok=True)
    target = tools / "blis"
    if target.exists():
        verify(target)
        return
    go = shutil.which(os.environ.get("GO", "go"))
    if not go:
        raise SystemExit("Install Go 1.27.4 to build BLIS or supply the binary via KVCUE_BLIS.")
    with TemporaryDirectory(dir=tools) as work:
        source = Path(work) / "source"
        binary = Path(work) / "blis"
        subprocess.run(["git", "clone", "--depth", "1", "--branch", TAG, URL, source], check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True)
        if head.strip() != REVISION:
            raise SystemExit("Unexpected BLIS revision. Refusing to build.")
        subprocess.run(
            [go, "build", "-mod=readonly", "-trimpath", "-p", "4", "-o", binary, "."],
            cwd=source,
            check=True,
        )
        verify(binary)
        binary.replace(target)


if __name__ == "__main__":
    main()
