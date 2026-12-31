"""Write matched worker-local serving schedules offline. Never launch GPU services."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from kvcue.serving.plan import MODEL, REVISION, SCENARIOS, Plan, schedule


@dataclass(frozen=True)
class Arm:
    gpu_prefix_cache: bool = True
    dynamo: bool = False
    lmcache: bool = False
    hints: bool = False


# Compare each stack with the same stack plus client hints. Keep the two
# vLLM workers even when every optional component is switched off.
ARMS = {
    "no-reuse": Arm(gpu_prefix_cache=False),
    "local": Arm(),
    "local-hints": Arm(hints=True),
    "local-dynamo": Arm(dynamo=True),
    "without-lmcache": Arm(dynamo=True, hints=True),
    "local-lmcache": Arm(lmcache=True),
    "without-dynamo": Arm(lmcache=True, hints=True),
    "without-hints": Arm(dynamo=True, lmcache=True),
    "kvcue": Arm(dynamo=True, lmcache=True, hints=True),
}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plan_study(root: Path, seeds: list[int], settings: Plan):
    if not seeds or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**63 for s in seeds):
        raise ValueError("use distinct nonnegative 63-bit seeds")
    root.mkdir(exist_ok=False, parents=True)
    order = []
    for scenario in SCENARIOS:
        for seed in seeds:
            trace = schedule(settings, seed, scenario)
            # The historical GPU study also generated server predictions.
            # Only client signals are in scope for the worker-local comparison.
            del trace["server"]
            folder = root / scenario / str(seed)
            folder.mkdir(parents=True)
            save(folder / "schedule.json", trace)
            names = list(ARMS)
            Random(f"local-v1/{scenario}/{seed}").shuffle(names)
            order.extend((scenario, seed, name) for name in names)
    manifest = dict(
        schema=1,
        mode="plan",
        study="worker-local-v1",
        model=MODEL,
        revision=REVISION,
        workers=2,
        shared_kv=False,
        lmcache_scope="private-per-worker",
        lmcache_host_mib_per_worker=2048,
        router_on="dynamo-kv",
        router_off="direct-vllm-least-outstanding",
        hint_action="known-prefix-one-token-warmup",
        settings=asdict(settings),
        seeds=seeds,
        scenarios=SCENARIOS,
        arms={name: asdict(arm) for name, arm in ARMS.items()},
        order=order,
    )
    save(root / "study.json", manifest)
    return len(order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/local-serving-plan"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[67, 68, 69])
    options = parser.parse_args()
    try:
        config = Path("configs/serving/paired.json")
        settings = Plan(**json.loads(config.read_text(encoding="utf-8")))
        count = plan_study(options.out, options.seeds, settings)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Planned {count} worker-local runs in {options.out}. No services or measurements.")


if __name__ == "__main__":
    main()
