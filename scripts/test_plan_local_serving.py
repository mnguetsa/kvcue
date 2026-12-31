"""The local plan holds inputs fixed and never implies a live result."""

import json
from itertools import product

import plan_local_serving as local
import pytest

from kvcue.serving.plan import SCENARIOS, Plan, schedule


def test_local_ablations_and_matched_inputs(tmp_path):
    root = tmp_path / "plan"
    settings = Plan()
    assert local.plan_study(root, [67], settings) == 18
    spec = json.loads((root / "study.json").read_text())
    assert spec["mode"] == "plan" and not spec["shared_kv"]
    assert spec["lmcache_scope"] == "private-per-worker"
    arms = spec["arms"]
    assert all(arms["kvcue"].values())
    assert not any(arms["no-reuse"].values())
    assert {
        (a["dynamo"], a["lmcache"], a["hints"]) for a in arms.values() if a["gpu_prefix_cache"]
    } == set(product((False, True), repeat=3))
    for component in ("hints", "dynamo", "lmcache"):
        assert arms[f"without-{component}"] == {**arms["kvcue"], component: False}
    for scenario in SCENARIOS:
        trace = json.loads((root / scenario / "67/schedule.json").read_text())
        previous = schedule(settings, 67, scenario)
        del previous["server"]
        assert trace == previous
        assert {a for s, seed, a in spec["order"] if (s, seed) == (scenario, 67)} == set(arms)
    assert not (root / "report.md").exists()
    with pytest.raises(FileExistsError):
        local.plan_study(root, [67], settings)
    with pytest.raises(ValueError):
        local.plan_study(tmp_path / "invalid", [67, 67], settings)
