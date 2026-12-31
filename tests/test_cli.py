"""CLI examples run without network access or credentials."""

import asyncio
import json
import sys
import tomllib
from unittest.mock import AsyncMock

import pytest

from kvcue import cli
from kvcue.vllm import CacheSample


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["kvcue", *args])
    cli.main()


@pytest.mark.parametrize("mode", ["off", "shadow", "smart", "active"])
def test_demo(monkeypatch, capsys, mode):
    invoke(monkeypatch, "demo", "--mode", mode)
    result = json.loads(capsys.readouterr().out)
    assert result["reused_tokens"] == (7680 if mode in ("smart", "active") else 0)
    if mode != "off":
        assert result["metrics"]["residency_estimates"] == 1
        assert result["placement"] == {
            "worker": "default",
            "cached_tokens": result["reused_tokens"],
        }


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
    assert cue.settings.heuristic_enabled is True
    assert cue.settings.heuristic_min_age_seconds == 60
    assert cue.settings.heuristic_min_turnovers == 1.0
    assert not cue._residency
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


@pytest.mark.parametrize(
    ("sample", "error"),
    [
        (CacheSample(65536, 16, 0, "0"), None),
        (CacheSample(65536, 32, 0, "0"), "block_size mismatch"),
        (None, "model_name"),
        (RuntimeError("private details"), "cannot read /metrics"),
    ],
)
def test_cache_metrics_probe(tmp_path, monkeypatch, capsys, sample, error):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KVCUE_APP_TOKEN", "a" * 32)
    invoke(monkeypatch, "init")
    config = tmp_path / "kvcue.toml"
    config.write_text(
        config.read_text() + '\n[workers.second]\nbase_url="https://worker.test"\nmodel="other"'
    )
    monkeypatch.setattr(cli.VLLMBackend, "healthy", AsyncMock(return_value=True))
    read = AsyncMock(side_effect=[CacheSample(65536, 16, 0, "0"), sample])
    monkeypatch.setattr(cli.VLLMBackend, "cache_sample", read)
    invoke(monkeypatch, "check")
    read.assert_not_awaited()
    if error:
        with pytest.raises(SystemExit) as exc:
            invoke(monkeypatch, "check", "--cache-metrics")
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "second" in err and error in err and "private details" not in err
    else:
        invoke(monkeypatch, "check", "--cache-metrics")
        assert "Cache metrics available" in capsys.readouterr().out
    assert read.await_count == 2


def test_no_cache_metrics_in_off_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KVCUE_APP_TOKEN", "a" * 32)
    invoke(monkeypatch, "init")
    config = tmp_path / "kvcue.toml"
    config.write_text(config.read_text().replace('mode = "shadow"', 'mode = "off"'))
    read = AsyncMock()
    monkeypatch.setattr(cli.VLLMBackend, "_read", read)
    with pytest.raises(SystemExit):
        invoke(monkeypatch, "check", "--cache-metrics")
    assert "requires an enabled mode" in capsys.readouterr().err
    read.assert_not_awaited()


@pytest.mark.parametrize(
    ("origin", "model", "endpoint", "error"),
    [
        ("b.test", "chat", None, "source for each worker"),
        ("b.test", "other", "b", "one model"),
        ("b.test", "chat", "a", "distinct event source"),
        ("a.test/v1/", "chat", "b", "distinct inference origin"),
    ],
)
def test_invalid_automatic_workers(tmp_path, monkeypatch, origin, model, endpoint, error):
    monkeypatch.setenv("KVCUE_APP_TOKEN", "a" * 32)
    config = tmp_path / "kvcue.toml"
    worker_b = f'kv_events_endpoint = "ipc:///run/kvcue/{endpoint}"' if endpoint else ""
    config.write_text(
        f"""
        [tenants]
        demo = "KVCUE_APP_TOKEN"
        [workers.a]
        base_url = "https://a.test"
        model = "chat"
        kv_events_endpoint = "ipc:///run/kvcue/a"
        [workers.b]
        base_url = "https://{origin}"
        model = "{model}"
        {worker_b}
        """
    )
    with pytest.raises(ValueError, match=error):
        cli.load_service(config)


@pytest.mark.parametrize(
    ("with_endpoint", "options", "error"),
    [
        (False, 'kv_events_topic = "kv"', "requires kv_events_endpoint"),
        (False, 'kv_events_endpoint = "tcp://localhost:5557"', "private ipc"),
        (False, "[residency]\nstale_seconds = 30", "require worker event endpoints"),
        (True, "[residency]\nunknown = 1", "invalid residency settings"),
        (True, "kv_events_topic = 123", "event topic"),
        (True, "[settings]\nassume_evicted_after_seconds = 15", "age-based eviction"),
        (True, "[residency]\nmax_blocks_per_worker = true", "index capacity"),
        (True, "[residency]\nmax_blocks_per_worker = 0", "index capacity"),
        (True, "[residency]\nstale_seconds = inf", "freshness"),
        (True, "[residency]\nstale_seconds = 0", "freshness"),
    ],
)
def test_invalid_residency_configuration(tmp_path, monkeypatch, with_endpoint, options, error):
    monkeypatch.setenv("KVCUE_APP_TOKEN", "a" * 32)
    config = tmp_path / "kvcue.toml"
    if with_endpoint:
        options = 'kv_events_endpoint = "ipc:///run/kvcue/a"\n' + options
    config.write_text(
        '[tenants]\ndemo = "KVCUE_APP_TOKEN"\n'
        '[workers.a]\nbase_url = "https://a.test"\nmodel = "chat"\n' + options
    )
    with pytest.raises(ValueError, match=error):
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
