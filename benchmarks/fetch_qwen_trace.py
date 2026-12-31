"""Fetch or verify the pinned Qwen chat trace."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

TRACE = Path(".tools/traces/qwen-a.jsonl")
COMMIT = "5f7439c51ec248a0c585f7d90a41a6f57773b912"
URL = (
    "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/"
    f"{COMMIT}/qwen_traceA_blksz_16.jsonl"
)
# The Git LFS pointer at COMMIT defines the exact file length and SHA-256.
SIZE = 56_354_493
SHA256 = "07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17"
ROWS = 43_058


def verify(path: Path) -> None:
    if path.stat().st_size != SIZE:
        raise ValueError(f"Expected {SIZE:,} bytes in {path}")
    digest = hashlib.sha256()
    rows = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024**2):
            digest.update(chunk)
            rows += chunk.count(b"\n")
    if digest.hexdigest() != SHA256 or rows != ROWS:
        raise ValueError(f"Expected the pinned {ROWS:,}-record Trace A in {path}")


def fetch(path: Path) -> None:
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        draft = Path(temp) / path.name
        with urlopen(URL, timeout=60) as response, draft.open("xb") as stream:
            while chunk := response.read(1024**2):
                if stream.tell() + len(chunk) > SIZE:
                    raise ValueError("Trace exceeded its pinned file size")
                stream.write(chunk)
        verify(draft)
        draft.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="check the local file offline")
    args = parser.parse_args()
    try:
        if args.verify_only:
            verify(TRACE)
        else:
            fetch(TRACE)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not verify Qwen Trace A. {exc}") from exc
    metadata = dict(url=URL, commit=COMMIT, sha256=SHA256, bytes=SIZE, rows=ROWS, block_tokens=16)
    TRACE.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Verified {ROWS:,} Qwen Trace A records in {TRACE}")
