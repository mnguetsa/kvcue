"""Offline orchestration checks. Never start, stop or inspect actual containers."""

import json

import pytest
import study

from kvcue.serving.plan import Plan
from kvcue.serving.report import summarize


def test_plan_only_and_duplicate_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(study.stack, "host", lambda: pytest.fail("must stay offline"))
    dry = tmp_path / "study"
    study.run(dry, Plan(), [67, 68], ["cross-client", "busy-owner"], True)
    manifest = json.loads((dry / "study.json").read_text())
    assert len(manifest["order"]) == 16
    assert (dry / "busy-owner/67/schedule.json").exists()
    assert not (dry / "report.md").exists()
    with pytest.raises(ValueError, match="schedule"):
        summarize(dry)
    with pytest.raises(ValueError, match="distinct"):
        study.run(tmp_path / "invalid", Plan(), [67, 67], ["cross-client"], True)
    with pytest.raises(FileExistsError):
        study.run(dry, Plan(), [67], ["cross-client"], True)


def test_interrupt_stops_owned_container(tmp_path, monkeypatch):
    stack = study.stack
    stopped = []
    monkeypatch.setattr(stack, "host", lambda: None)
    monkeypatch.setattr(stack, "check", lambda: print(json.dumps({"id": "image"})))
    monkeypatch.setattr(stack, "start", lambda mode: "ours")
    monkeypatch.setattr(stack, "command", lambda *args: "image")
    monkeypatch.setattr(stack, "stop", stopped.append)

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(study, "execute", interrupt)
    dest = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        study.run(dest, Plan(), [67], ["cross-client"], False)
    assert stopped == ["ours"]
    assert json.loads((dest / "status.json").read_text())["state"] == "incomplete"
    assert not (dest / "report.md").exists()
