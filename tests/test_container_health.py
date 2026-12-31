"""Exercise the image health check without a Docker dependency."""

import runpy
from pathlib import Path

import pytest

probe = runpy.run_path(str(Path(__file__).parents[1] / "tools/container_health.py"))


@pytest.mark.parametrize(
    ("command", "port"),
    [
        ("kvcue serve --config /etc/kvcue/config.toml --host 0.0.0.0", 8787),
        ("python /app/.venv/bin/kvcue serve --port 8789", 8789),
        ("docker-init -- kvcue serve --port=9000 --config settings.toml", 9000),
    ],
)
def test_probe_follows_serve_port(command, port):
    cmdline = b"\0".join(command.encode().split()) + b"\0"
    assert probe["serve_port"](cmdline) == port
