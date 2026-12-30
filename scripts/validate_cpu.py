"""Download pinned public weights or run two isolated CPU workers offline."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from kvcue.experiments.paired import environment
from kvcue.validation.benchmark import ATOL, FILES, MODEL, REVISION, RTOL, STEPS, worker

SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"


def model_path(download):
    path = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=FILES,
            cache_dir=".tools/hf",
            local_files_only=not download,
            max_workers=2,
        )
    )
    if not all((path / name).is_file() for name in FILES):
        raise ValueError("incomplete model snapshot, run make setup-hardware")
    with (path / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("unexpected Qwen3 weights checksum")
    return path


def report(result):
    lines = [
        "# CPU prefix reuse",
        "",
        f"{result['model']} · FP32 · {result['system']} {result['machine']} · "
        f"{result['threads']} threads · paired trials per length {result['repeats']}.",
        "",
        "Two sequential processes share a local file. Times are milliseconds.",
        "The model and filesystem cache are warm. Cold means no prefix KV at the receiver.",
        "",
        "## Time to first token",
        "",
        "Medians with observed ranges. Advance work is the time between starting the read",
        "and having a usable cache in the prepared trial. The inclusive column counts it.",
        "",
        "| Prefix | Cold | Demand | Prepared | Advance work | Prepared inclusive |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    components = []
    for length, case in result["cases"].items():
        source = case["source"]
        cold, demand, ready = [
            [row for row in case["samples"] if row["mode"] == mode]
            for mode in ("cold", "demand", "prepared")
        ]
        times = [[r["ttft_ms"] for r in rows] for rows in (cold, demand, ready)]
        times.append([r["with_preparation_ms"] - r["ttft_ms"] for r in ready])
        times.append([r["with_preparation_ms"] for r in ready])
        cells = " | ".join(f"{median(t):.2f} ({min(t):.2f}–{max(t):.2f})" for t in times)
        lines.append(f"| {length} | {cells} |")
        values = [
            case["kv_bytes"] / 2**20,
            *(median(r[k] for r in source) for k in ("prefill_ms", "encode_ms", "write_ms")),
            *(median(r[k] for r in demand) for k in ("read_ms", "restore_ms", "inference_ms")),
        ]
        cells = " | ".join(f"{value:.2f}" for value in values)
        components.append(f"| {length} | {cells} | {case['max_abs_error']:.3g} |")
    lines.extend(
        [
            "",
            "## Publication and on-demand restore",
            "",
            "Source publication is separate. Component medians need not sum to median TTFT.",
            "",
            "| Prefix | KV MiB | Source prefill | Encode | Write + fsync | Read | "
            "Verify + restore | Suffix | Max logit error |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *components,
            "",
            f"All {result['steps']} greedy tokens matched per length. All logits passed "
            f"atol={result['atol']} and rtol={result['rtol']}.",
            "",
            "Demand includes reading, verifying and restoring KV. Prepared starts after restore.",
            "No network, concurrent load, prediction errors or GPU transfers were measured.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="prepare the model only")
    parser.add_argument("--out", type=Path, default=Path("runs/cpu-validation"))
    parser.add_argument("--tokens", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("repeats and threads must be positive")
    if len(set(args.tokens)) != len(args.tokens) or not all(1 <= n <= 2048 for n in args.tokens):
        parser.error("use distinct prefix lengths between 1 and 2048")
    if not args.download and args.out.exists():
        parser.error("choose a new output directory")
    try:
        weights = model_path(args.download)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc}. Check make setup-hardware.")
    if args.download:
        print(f"Verified {MODEL} at {REVISION}")
        return
    cases = {length: {} for length in args.tokens}
    with TemporaryDirectory(dir=".tools") as storage:
        for role in ("source", "destination"):
            print(f"Running {role} worker...", flush=True)
            # Shut down the publisher before loading a fresh receiver on a small machine.
            with ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                rows = pool.submit(
                    worker, role, weights, Path(storage), args.tokens, args.threads, args.repeats
                ).result()
            for length in cases:
                cases[length].update(rows[length])
    result = dict(
        **environment(),
        model=MODEL,
        model_revision=REVISION,
        weights_sha256=SHA256,
        versions={name: version(name) for name in ("torch", "transformers", "safetensors")},
        dtype="float32",
        attention="sdpa",
        threads=args.threads,
        repeats=args.repeats,
        warmups=1,
        seed=42,
        steps=STEPS,
        atol=ATOL,
        rtol=RTOL,
        cases=cases,
    )
    text = report(result)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.out / "report.md").write_text(text)
    print(text)
    print(f"Saved {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
