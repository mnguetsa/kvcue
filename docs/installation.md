# Installation

KVCue requires Python 3.11 or newer. Use Git for the GitHub install.
The demo works on a CPU. Connecting a live model requires a separate
vLLM server with prefix caching.

## Install from GitHub

Create an isolated environment. The commands in these guides use a POSIX shell.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "kvcue[server] @ git+https://github.com/mnguetsa/kvcue.git@main"
```

The `server` extra includes the SDK, CLI, vLLM connector, Starlette,
Uvicorn and the dependencies for [optional vLLM KV events](automatic-residency.md).
For an embedded Python application, the base package includes the SDK,
CLI and the default heuristic that uses vLLM's `/metrics`.

```sh
python -m pip install "kvcue @ git+https://github.com/mnguetsa/kvcue.git@main"
```

## Install from a checkout

Choose a checkout for the examples, benchmark tools, container build
or Kubernetes manifest. Use an activated virtual environment.

```sh
git clone https://github.com/mnguetsa/kvcue.git
cd kvcue
python -m pip install '.[server]'
```

For repeatable deployments, replace `@main` in the GitHub install with a
tested commit SHA or install a wheel built from that revision. See
[building and testing](development.md).

## Check the installation

```sh
kvcue --version
kvcue demo --mode shadow
python -m pip check
```

Look for `"backend": "in-memory"`, `"would_warm": 1` and `"reused_tokens": 0`.
The demo needs neither model weights nor a network connection after installation.

## Upgrade

```sh
python -m pip install --upgrade "kvcue[server] @ git+https://github.com/mnguetsa/kvcue.git@main"
kvcue --version
```

Keep the previous wheel and configuration together for rollback. To compare a
new template without touching the current configuration, use
`kvcue init --config kvcue.example.toml` in a directory where that file does
not exist. Restarting a controller invalidates its handles and cache salts.

[Send your first hint](quickstart.md){ .md-button .md-button--primary }
