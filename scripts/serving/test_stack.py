"""Static and mocked launcher contracts. Never contact Docker or serving endpoints."""

import json
import subprocess
from unittest.mock import patch

import pytest
import runtime
import stack


def option(args, name):
    return args[args.index(name) + 1]


def test_two_worker_contract():
    empty, baseline = runtime.commands("local")
    caches, shared = runtime.commands("shared")
    assert not empty and len(caches) == 2
    assert shared[0] == baseline[0]
    assert option(shared[0][1], "--router-mode") == "kv"
    assert option(shared[0][1], "--router-min-initial-workers") == "2"
    for i, (device, server) in enumerate(caches):
        env, worker = shared[i + 1]
        assert baseline[i + 1] == (env, worker[:-2])
        assert device["CUDA_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == str(i)
        assert env["DYN_SYSTEM_PORT"] == str(8090 + i)
        assert option(server, "--http-port") == str(8080 + i)
        assert int(option(server, "--chunk-size")) == 256
        assert json.loads(option(server, "--l2-adapter")) == {
            "type": "fs",
            "base_path": runtime.L2,
            "shared": True,
        }
        kv = json.loads(option(worker, "--kv-transfer-config"))
        assert kv["kv_connector"] == "LMCacheMPConnector"
        assert kv["kv_connector_extra_config"]["lmcache.mp.port"] == int(option(server, "--port"))
        assert option(worker, "--revision") == runtime.REVISION
        assert option(worker, "--model") == runtime.CACHE_MODEL
        assert option(worker, "--served-model-name") == runtime.MODEL
        assert option(worker, "--max-num-seqs") == "8"
        assert option(worker, "--dtype") == "bfloat16"
        assert option(worker, "--block-size") == "16"
        events = json.loads(option(worker, "--kv-events-config"))
        assert events["enable_kv_cache_events"] and events["endpoint"].endswith(str(20080 + i))


def test_private_host_pools_and_gpu_pressure():
    caches, private = runtime.commands("private")
    _, local = runtime.commands("local")
    _, shared = runtime.commands("shared")
    assert private[0] == local[0]
    assert len(caches) == 2
    for i, (device, server) in enumerate(caches):
        env, worker = private[i + 1]
        assert device["CUDA_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == str(i)
        assert option(server, "--l1-size-gb") == "2"
        assert option(server, "--http-port") == str(8080 + i)
        assert "--l2-adapter" not in server
        assert option(server, "--port") == str(5555 + i)
        kv = json.loads(option(worker, "--kv-transfer-config"))
        assert kv["kv_connector_extra_config"] == {
            "lmcache.mp.host": "127.0.0.1",
            "lmcache.mp.port": 5555 + i,
        }
        assert "--num-gpu-blocks-override" not in worker
        assert "--num-gpu-blocks-override" not in local[i + 1][1]
        assert "--num-gpu-blocks-override" not in shared[i + 1][1]


def test_launch_limits():
    for mode, count in (("local", 3), ("private", 5), ("shared", 5)):
        cmd = stack.launch(mode, "sha256:image")
        ports = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--publish"]
        assert len(ports) == count and all(p.startswith("127.0.0.1:") for p in ports)
        assert "--pull=never" in cmd and "HF_HUB_OFFLINE=1" in cmd and "--rm" in cmd
        assert option(cmd, "--label") == stack.LABEL
        assert ("--tmpfs" in cmd) == (mode == "shared")
        assert cmd[-3:] == ["sha256:image", "/kvcue.py", mode]


def test_registered_layout_required():
    status = {
        "chunk_size": 256,
        "registered_gpu_ids": [0],
        "cache_context_meta": {"0": {"model_name": runtime.CACHE_MODEL, "world_size": 1}},
    }

    def response(port, path):
        if path == "metrics":
            return f'vllm:prompt_tokens_total{{worker_id="{port:x}"}} 0'.encode()
        return json.dumps(
            {
                "status": status,
                "v1/models": {"data": [{"id": runtime.MODEL}]},
                "openapi.json": {"paths": {"/cache/prefetches": {"post": {}}}},
            }[path]
        ).encode()

    with patch.object(stack, "read", response):
        assert stack.ready("shared")
        assert stack.ready("private")
        status["cache_context_meta"]["0"]["model_name"] = runtime.MODEL
        with pytest.raises(RuntimeError, match="TP1"):
            stack.ready("shared")
        with pytest.raises(RuntimeError, match="TP1"):
            stack.ready("private")
        status["cache_context_meta"]["0"]["model_name"] = runtime.CACHE_MODEL
        status["cache_context_meta"]["0"]["world_size"] = 2
        with pytest.raises(RuntimeError, match="TP1"):
            stack.ready("shared")
        status["registered_gpu_ids"] = []
        assert not stack.ready("shared")
        assert not stack.ready("private")
        assert stack.ready("local")


@pytest.mark.parametrize("current", ["mine", "replacement"])
def test_failed_start_cleans_up_only_owned_container(current):
    with (
        patch.object(stack, "check", return_value="image"),
        patch.object(stack, "command", return_value="mine"),
        patch.object(stack, "running", return_value=current),
        patch.object(stack, "ready", side_effect=RuntimeError("failed")),
        patch.object(stack.subprocess, "run", side_effect=subprocess.TimeoutExpired("logs", 10)),
        patch.object(stack, "stop") as stop,
        pytest.raises((RuntimeError, subprocess.TimeoutExpired)),
    ):
        stack.start("shared")
    if current == "mine":
        stop.assert_called_once_with("mine")
    else:
        stop.assert_not_called()
