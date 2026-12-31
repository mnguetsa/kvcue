"""Offline CPU protocol checks. These tests never load vLLM or start servers."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cpu_cache
import pytest

from kvcue.serving.cpu_cache import CHUNK, OUTPUT, SCOPES, options, prefix, publish, validate


def result(cached=0, token=5):
    def generate(prompts, params, use_tqdm):
        return [
            SimpleNamespace(
                finished=True,
                prompt_token_ids=prompts[0]["prompt_token_ids"],
                outputs=[SimpleNamespace(token_ids=[token] * OUTPUT)],
                num_cached_tokens=cached,
                metrics=SimpleNamespace(first_token_latency=0.01),
            )
        ]

    return generate


def fixture():
    engine, cache = Mock(), Mock()
    responses = [result(hit) for _ in SCOPES for hit in (0, CHUNK)]
    engine.generate.side_effect = lambda *a, **kw: responses.pop(0)(*a, **kw)
    warms = [dict(status="completed", found_keys=n, total_keys=1) for n in (1, 0)]
    cache.prefetch.side_effect = iter(warms)
    return engine, cache, responses, warms


def different_revision():
    client = Mock()
    client.prefetch.return_value = dict(status="completed", found_keys=0, total_keys=1)
    return client


def test_reject_cross_revision_hit():
    engine, cache, _, _ = fixture()
    other = different_revision()
    other.prefetch.return_value["found_keys"] = 1
    with pytest.raises(RuntimeError, match="revision isolation"):
        validate(engine, None, cache, "model", other)


@pytest.mark.parametrize("index, total", [(0, 2), (1, 0)])
def test_prefetch_must_actually_check_one_key(index, total):
    engine, cache, _, warms = fixture()
    warms[index]["total_keys"] = total
    with pytest.raises(RuntimeError, match="load the public chunk|isolation"):
        validate(engine, None, cache, "model", different_revision())


def test_real_connector_configuration():
    server = cpu_cache.server_command("/data", 123, 456)
    assert json.loads(server[-1]) == {"type": "fs", "base_path": "/data", "shared": True}
    config = options("test", 123, "float32", "pinned")
    assert config["revision"] == "pinned"
    transfer = config["kv_transfer_config"]
    extra = transfer["kv_connector_extra_config"]
    assert transfer["kv_connector"] == "LMCacheMPConnector"
    assert not config["enable_prefix_caching"]
    assert extra["lmcache.mp.port"] == int(server[server.index("--port") + 1])
    assert (
        extra["lmcache.mp.mp_transfer_mode"]
        == server[server.index("--supported-transfer-mode") + 1]
    )


def test_cold_and_resumed_inputs_match_with_a_different_publisher_suffix():
    source = Mock()
    source.generate.side_effect = result()
    publish(source, None)
    engine, cache, responses, _ = fixture()
    other = different_revision()
    rows = validate(engine, None, cache, "model", other)
    other.prefetch.assert_called_once_with("model", prefix("prefetch"), "")
    assert not responses
    for i, group in enumerate(SCOPES):
        prompt = source.generate.call_args_list[i].args[0][0]
        cold, resumed = (
            call.args[0][0] for call in engine.generate.call_args_list[2 * i : 2 * i + 2]
        )
        assert cold["cache_salt"] != resumed.get("cache_salt", "")
        assert cold["prompt_token_ids"] == resumed["prompt_token_ids"]
        assert prompt["prompt_token_ids"][:CHUNK] == cold["prompt_token_ids"][:CHUNK]
        assert prompt["prompt_token_ids"][CHUNK:] != cold["prompt_token_ids"][CHUNK:]
        assert rows[group]["resumed"]["ttft_ms"] == 10
    assert [c.args for c in cache.prefetch.call_args_list] == [
        ("model", prefix("prefetch"), ""),
        ("model", prefix("private"), "tenant-b"),
    ]


@pytest.mark.parametrize(
    "index, replacement, match",
    [
        (0, result(CHUNK), "cross-scope"),
        (1, result(), "reuse"),
        (3, result(CHUNK, 7), "outputs differ"),
        (5, result(None), "cached-token"),
    ],
)
def test_reject_incomplete_evidence(index, replacement, match):
    engine, cache, responses, _ = fixture()
    responses[index] = replacement
    with pytest.raises(RuntimeError, match=match):
        validate(engine, None, cache, "model", different_revision())


@pytest.mark.parametrize("index,found", [(0, 0), (1, 1)])
def test_reject_missing_public_or_leaked_private_load(index, found):
    engine, cache, _, warms = fixture()
    warms[index]["found_keys"] = found
    with pytest.raises(RuntimeError, match="isolation|shared L2"):
        validate(engine, None, cache, "model", different_revision())


def test_sequential_workers_keep_only_shared_l2(tmp_path, monkeypatch):
    model = tmp_path / "weights"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen3","vocab_size":128}')
    (model / "model.safetensors").write_bytes(b"fixture")
    sequence = []
    stages = []

    @contextmanager
    def server(l2, env):
        stages.append(l2)
        sequence.append("open")
        yield 123, "http://localhost:456"
        sequence.append("closed")

    def run(args, *, input, env, **kwargs):
        stage, path, _, _, _, output, revision = json.loads(input)
        assert len(revision) == 64
        assert Path(path).resolve() == model
        assert env["HF_HUB_OFFLINE"] == "1"
        sequence.append(stage)
        if stage == "source":
            for name in SCOPES:
                (stages[-1] / f"{name}.data").write_bytes(b"abc")
        Path(output).write_text("{}")

    versions = {"lmcache": "0.5.8", "vllm": "0.35.0+cpu"}
    monkeypatch.setattr(cpu_cache.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cpu_cache.shutil, "which", lambda _: "lmcache")
    monkeypatch.setattr(cpu_cache, "version", versions.get)
    monkeypatch.setattr(cpu_cache, "server", server)
    monkeypatch.setattr(cpu_cache.subprocess, "run", run)
    out = tmp_path / "out"
    cpu_cache.run(out, str(model), "float32")
    assert stages[0] == stages[1] and not stages[0].exists()
    assert sequence == ["open", "source", "closed", "open", "target", "closed"]
    assert json.loads((out / "report.json").read_text())["shared_l2"]["objects"] == 3
