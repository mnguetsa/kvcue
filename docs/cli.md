# CLI reference

Use `kvcue demo` to test the package offline. Use `init`, `check` and
`serve` to run the [HTTP service](api.md). Both `check` and `serve` require
the [server extra](installation.md).

```sh
kvcue --version
kvcue --help
kvcue serve --help
```

You can also use `python -m kvcue` with the same arguments. Every command
accepts `-h` or `--help`.

## demo

```sh
kvcue demo
kvcue demo --mode shadow
```

The demo registers a synthetic 7,680-token history on an idle in-memory
worker. It sends a typing hint without a cache estimate. KVCue checks
the simulated cache and detects a miss in each enabled mode. The demo
reads no configuration and needs no GPU, credentials or network.

| `--mode` | Immediate decision | Final counter | `reused_tokens` |
| --- | --- | --- | ---: |
| `smart` (demo default) | `queued` | `completed` | 7,680 |
| `active` | `queued` | `completed` | 7,680 |
| `shadow` | `queued` | `would_warm` | 0 |
| `off` | `off` | `off` | 0 |

`decision` records admission. After the check, `placement` reports the
selected worker and its current cached-token estimate (`null` in off mode).
Check `metrics` for the final outcome. See the [benchmarking guide](benchmarking.md)
for latency measurements with an inference worker.

## init

```sh
kvcue init --config staging.toml
```

Creates a new [configuration file](configuration.md) in `shadow` mode.
Omit `--config` to write `kvcue.toml` in the working directory. The parent
directory must exist. If the file already exists, KVCue exits with an
error and preserves it.

The template enables typing and resume hints, text decision logs and
one worker at `http://127.0.0.1:8000`. Set its `model` and `base_url`
to match your [vLLM setup](quickstart.md). By default KVCue can infer
likely eviction from elapsed time and the worker's `/metrics`. Add
[KV events](automatic-residency.md) for per-worker prefix estimates
and automatic worker selection.

## check

Set the environment variables named in the file. For a local test with
the template, generate an application credential in the same shell.

```sh
export KVCUE_APP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
kvcue check --config staging.toml
```

The command validates configuration and credentials, checks `/health` on
every configured worker, then exits. Expect `Ready in shadow mode` with
the template. In `off` mode, KVCue validates the configuration but skips
worker health checks.

To check the [default residency heuristic](automatic-residency.md#default-heuristic)
before rollout, also run this command in an enabled mode.

```sh
kvcue check --config staging.toml --cache-metrics
```

The extra check reads `/metrics` on each worker without generating tokens.
It requires a usable capacity and prefill counter for the configured model
and engine, with a matching block size. It exits with status 2 on failure.
If the worker reports a local model path, set vLLM's `--served-model-name`
to the same name as `model` in KVCue and restart vLLM. Plain `check` and
`/readyz` still work with deployments that omit the optional metrics.

Neither form of `check` verifies KV event delivery. Start `kvcue serve`
and run the [optional KV event check](verification.md#verify-kv-events).
It sends one real inference request and checks the resulting cached prefix.
For a live application, inspect [tenant counters](monitoring.md#tenant-counters).
Verify worker metrics, model selection and [actual prefix reuse](verification.md)
before [enabling warm-ups](deployment.md).

## serve

```sh
kvcue serve --config staging.toml --host 127.0.0.1 --port 8787
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `kvcue.toml` | TOML file read at startup by `check` and `serve`. |
| `--host HOST` | `127.0.0.1` | Listener address. Use a private, protected network for non-loopback access. |
| `--port PORT` | `8787` | Integer from 1 to 65,535. |

The service runs one controller in the foreground. From another shell,
check process health and then readiness.

```sh
curl -fsS http://127.0.0.1:8787/healthz
curl -fsS http://127.0.0.1:8787/readyz
```

Both endpoints return `ok` on success. Use the [HTTP example](api.md) to
send a hint and [read the decision log](monitoring.md). Stop the service
with Ctrl+C. Restart it after editing settings and register histories
again because handles and salts live in memory.

## Common errors

Argument and configuration errors exit with status `2`. A successful
`check` exits with status `0`. See [troubleshooting](troubleshooting.md)
for runtime issues.

| Message | What to check |
| --- | --- |
| `install the kvcue[server] extra` | Install the server extra in the interpreter used by the command. |
| `could not read a valid TOML configuration` | Check the working directory, `--config` path, permissions and TOML syntax. |
| `a credential environment variable is unset` | Export each referenced credential in the service environment. |
| `backend unavailable` | Verify every worker URL, health endpoint and worker credential from the service network. |
