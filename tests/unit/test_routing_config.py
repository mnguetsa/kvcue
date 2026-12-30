"""Routing configuration and trace validation independent of a simulator executable."""

import json
from pathlib import Path

import pytest

from kvcue.adapters.blis_routing import Routing, explain_routes
from kvcue.contracts import Result

CONFIG = Path(__file__).resolve().parents[2] / "configs/blis"


@pytest.mark.parametrize(
    "policy,delay", [("unknown", 0), ("cache-aware", -1), ("load-only", 50), ("load-queue", 1)]
)
def test_reject_invalid_or_ineffective_settings(policy, delay):
    with pytest.raises(ValueError):
        Routing(policy, delay)


def test_config_derives_model_and_block_width_and_keeps_reference(tmp_path):
    original = (CONFIG / "scenario.yaml").read_text().replace("block_size: 16", "block_size: 8")
    (tmp_path / "scenario.yaml").write_text(original)
    policy = Routing("cache-aware", 1500)
    name = policy.prepare(CONFIG, tmp_path, "scenario.yaml")
    assert (tmp_path / "scenario.yaml").read_text() == original
    assert (tmp_path / name).read_text() == original.replace("load-only.yaml", "picker.yaml")
    config = (tmp_path / "picker.yaml").read_text()
    assert "modelName: llama-3.1-70b-instruct" in config
    assert "blockSizeTokens: 8" in config and "speculativeIndexing: false" in config
    assert policy.flags() == ["--kv-event-delay", "1500"]
    assert Routing().flags() == []
    assert Routing().prepare(CONFIG, tmp_path, "scenario.yaml") == "scenario.yaml"


def test_no_silent_fallback_to_a_different_policy(tmp_path):
    (tmp_path / "scenario.yaml").write_text("model: test\n")
    with pytest.raises(ValueError, match="one model"):
        Routing("cache-aware").prepare(CONFIG, tmp_path, "scenario.yaml")


def test_logged_placement_must_be_a_winner(tmp_path):
    log = tmp_path / "blis.log"
    log.write_text(
        "[llm-d] Request admitted requestID=request_1\n"
        "[llm-d] Completed running filter plugins remainingEndpoints=2\n"
        "[llm-d] Active request counts endpointCounts=map[default/instance-0-rank-0:1 "
        "default/instance-1-rank-0:0]\n"
        "[llm-d] Calculated score plugin=active-request-scorer/active-request-scorer "
        "endpoint=default/instance-1-rank-0 score=1\n"
        "[llm-d] Calculated score plugin=active-request-scorer/active-request-scorer "
        "endpoint=default/instance-0-rank-0 score=0\n"
    )
    winner = Result(1, 25, "completed", "instance_1", 10, 0, 15, 32)
    explain_routes(tmp_path, Routing(), [winner], 1)
    record = json.loads((tmp_path / "routing.jsonl").read_text())
    assert record["kind"] == "warmup"
    assert record["candidates"]["instance_1"]["score"] == 1
    loser = Result(1, 25, "completed", "instance_0", 10, 0, 15, 32)
    with pytest.raises(ValueError, match="disagrees"):
        explain_routes(tmp_path, Routing(), [loser], 1)
