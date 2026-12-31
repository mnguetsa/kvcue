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


@pytest.mark.parametrize("style", ["text", "json", "off", None])
def test_service_decisions_are_final_and_redacted(tmp_path, monkeypatch, capsys, style):
    config = tmp_path / "kvcue.toml"
    invoke(monkeypatch, "init", "--config", str(config))
    template = config.read_text()
    assert tomllib.loads(template)["observability"]["decision_log"] == "text"
    if style is None:
        template = (
            template.split("[observability]")[0] + "[tenants]" + template.split("[tenants]")[1]
        )
    else:
        template = template.replace('decision_log = "text"', f'decision_log = "{style}"')
    config.write_text(template)
    monkeypatch.setenv("KVCUE_APP_TOKEN", "private-credential-" * 2)
    capsys.readouterr()

    async def run():
        async def idle(self):
            return False

        monkeypatch.setattr(cli.VLLMBackend, "busy", idle)
        cue, _ = cli.load_service(config)
        async with cue:
            handle = cue.register("demo", [987654321] * 4097)
            assert cue.hint("demo", handle, cached_tokens=0) == "queued"
            await cue.drain()
            assert cue.hint("demo", handle, event="private_untrusted") == "ignored_event"
            assert cue.hint("demo", "private_handle", event="resume") == "unknown"
            assert cue.hint("demo", handle, cached_tokens=4096) == "resident_or_short"

    asyncio.run(run())
    lines = capsys.readouterr().out.splitlines()
    if style == "text":
        assert lines == [
            "INFO mode=shadow event=typing tokens=4096 decision=would_warm",
            "INFO mode=shadow event=other tokens=- decision=ignored_event",
            "INFO mode=shadow event=resume tokens=- decision=unknown",
            "INFO mode=shadow event=typing tokens=4096 decision=resident_or_short",
        ]
    elif style == "json":
        assert [json.loads(line) for line in lines] == [
            dict(mode="shadow", event="typing", tokens=4096, decision="would_warm"),
            dict(mode="shadow", event="other", tokens=None, decision="ignored_event"),
            dict(mode="shadow", event="resume", tokens=None, decision="unknown"),
            dict(mode="shadow", event="typing", tokens=4096, decision="resident_or_short"),
        ]
    else:
        assert not lines


@pytest.mark.parametrize(
    "option",
    [
        'decision_log = "debug"',
        "decision_log = true",
        'unknown = "value"',
        'metrics_token_env = "KVCUE_APP_TOKEN"',
        'metrics_token_env = "WORKER_TOKEN"',
        'metrics_token_env = "MISSING_TOKEN"',
        'metrics_token_env = "TOO_SHORT"',
    ],
)
def test_invalid_observability_configuration(tmp_path, monkeypatch, option):
    config = tmp_path / "kvcue.toml"
    invoke(monkeypatch, "init", "--config", str(config))
    template = config.read_text().replace('decision_log = "text"', option)
    config.write_text(template + '\napi_key_env = "WORKER_TOKEN"\n')
    monkeypatch.setenv("KVCUE_APP_TOKEN", "private-app-" * 3)
    monkeypatch.setenv("WORKER_TOKEN", "private-worker-" * 3)
    monkeypatch.setenv("TOO_SHORT", "private")
    monkeypatch.delenv("MISSING_TOKEN", raising=False)
    with pytest.raises(ValueError) as error:
        cli.load_service(config)
    assert "private" not in str(error.value)
