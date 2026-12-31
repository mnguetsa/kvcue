"""CLI examples run without network access or credentials."""

import asyncio
import json
import sys
import tomllib

import pytest

from kvcue import cli


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["kvcue", *args])
    cli.main()


@pytest.mark.parametrize("mode", ["off", "shadow", "smart", "active"])
def test_demo(monkeypatch, capsys, mode):
    invoke(monkeypatch, "demo", "--mode", mode)
    result = json.loads(capsys.readouterr().out)
    assert result["reused_tokens"] == (7680 if mode in ("smart", "active") else 0)


def test_init_and_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    invoke(monkeypatch, "init")
    config = tmp_path / "kvcue.toml"
    assert tomllib.loads(config.read_text())["settings"]["mode"] == "shadow"
    with pytest.raises(SystemExit):
        invoke(monkeypatch, "init")
    monkeypatch.delenv("KVCUE_APP_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        invoke(monkeypatch, "check")
    key = "test-key-" * 5
    monkeypatch.setenv("KVCUE_APP_TOKEN", key)
    cue, _ = cli.load_service(config)
    assert cue.settings.allowed_hints == ("typing", "resume")
    asyncio.run(cue.aclose())
    config.write_text(config.read_text().replace('mode = "shadow"', 'mode = "off"'))
    invoke(monkeypatch, "check")
    out, err = capsys.readouterr()
    assert "Ready in off mode" in out and "already exists" in err
    assert key not in out + err


def test_reject_duplicate_secrets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    invoke(monkeypatch, "init")
    config = tmp_path / "kvcue.toml"
    config.write_text(config.read_text().replace("[tenants]", '[tenants]\nb = "SECOND"'))
    for name in ("KVCUE_APP_TOKEN", "SECOND"):
        monkeypatch.setenv(name, "placeholder-" * 3)
    with pytest.raises(ValueError, match="distinct"):
        cli.load_service(config)
