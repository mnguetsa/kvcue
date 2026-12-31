"""Command-line entry point for the installed package."""

import argparse
import asyncio
import json
import os
import re
import tomllib
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

from . import KVCue, Settings, VLLMBackend, VLLMEvents


class _Memory:
    """Small deterministic backend for the offline smoke test."""

    block_size = 16

    def __init__(self):
        self.items = set()

    async def start(self):
        pass

    def estimate(self, token_ids, *, cache_salt):
        return len(token_ids) if (cache_salt, token_ids) in self.items else 0

    async def busy(self):
        return False

    async def healthy(self):
        return True

    async def warm(self, token_ids, *, cache_salt):
        self.items.add((cache_salt, token_ids))

    async def aclose(self):
        self.items.clear()


async def demo(mode):
    backend = _Memory()
    workers = {"default": backend}
    async with KVCue(workers, settings=Settings(mode=mode), residency=workers) as cue:
        tokens = tuple(range(7680))
        key = cue.register("demo", tokens)
        decision = cue.hint("demo", key, event="typing")
        await cue.drain()
        reused = (cue.cache_salt("demo"), tokens) in backend.items
        if reused != (mode in ("active", "smart")):
            raise RuntimeError("offline cache check failed")
        print(
            json.dumps(
                dict(
                    backend="in-memory",
                    mode=mode,
                    decision=decision,
                    placement=cue.placement("demo", key),
                    reused_tokens=len(tokens) if reused else 0,
                    metrics=cue.metrics("demo"),
                ),
                indent=2,
            )
        )


def _secret(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Z_][A-Z_0-9]*", name):
        raise ValueError("use an environment variable name for each credential")
    if not os.getenv(name):
        raise ValueError("a credential environment variable is unset")
    return os.environ[name]


def _decision_logger(style):
    if style == "off":
        return None
    if style not in ("text", "json"):
        raise ValueError("decision_log must be off, text or json")

    def write(record):
        if style == "json":
            line = json.dumps(record, separators=(",", ":"))
        else:
            line = "INFO " + " ".join(
                f"{key}={value if value is not None else '-'}" for key, value in record.items()
            )
        print(line, flush=True)

    return write


def load_service(path: Path):
    try:
        from .server import create_app
    except ImportError:
        raise ValueError("install the kvcue[server] extra") from None
    try:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("could not read a valid TOML configuration") from None
    if set(config) - {"settings", "tenants", "workers", "observability", "residency"}:
        raise ValueError("unknown configuration table")
    obs = config.get("observability", {})
    if not isinstance(obs, dict) or set(obs) - {"decision_log", "metrics_token_env"}:
        raise ValueError("invalid observability settings")
    log = _decision_logger(obs.get("decision_log", "off"))
    metrics_token = _secret(obs["metrics_token_env"]) if "metrics_token_env" in obs else None
    try:
        settings = Settings(**config.get("settings", {}))
    except (TypeError, OverflowError):
        raise ValueError("invalid settings") from None
    tenants = config.get("tenants")
    workers = config.get("workers")
    if not isinstance(tenants, dict) or not 1 <= len(tenants) <= settings.max_tenants:
        raise ValueError("configure tenants within the tenant limit")
    if not isinstance(workers, dict) or not workers:
        raise ValueError("configure at least one worker")
    auth = {_secret(name): tenant for tenant, name in tenants.items()}
    if len(auth) != len(tenants):
        raise ValueError("use distinct tenant credentials")
    limits = config.get("residency", {})
    if not isinstance(limits, dict) or set(limits) - {"max_blocks_per_worker", "stale_seconds"}:
        raise ValueError("invalid residency settings")
    sources = {}
    backends = {}
    for worker, spec in workers.items():
        required = {"base_url", "model"}
        allowed = required | {"api_key_env", "kv_events_endpoint", "kv_events_topic"}
        if not isinstance(spec, dict) or not required <= spec.keys() <= allowed:
            raise ValueError("invalid worker settings, check base_url and model")
        if "kv_events_endpoint" in spec:
            sources[worker] = VLLMEvents(
                spec["kv_events_endpoint"],
                topic=spec.get("kv_events_topic", "kv"),
                block_size=settings.block_size,
                max_blocks=limits.get("max_blocks_per_worker", 65536),
                stale_seconds=limits.get("stale_seconds", 60.0),
            )
        elif "kv_events_topic" in spec:
            raise ValueError("kv_events_topic requires kv_events_endpoint")
        secret = _secret(spec["api_key_env"]) if "api_key_env" in spec else None
        if secret is not None and (secret in auth or secret == metrics_token):
            raise ValueError("use a separate credential for vLLM")
        backends[worker] = VLLMBackend(
            spec["base_url"], spec["model"], api_key=secret, timeout=settings.timeout_seconds
        )
    if limits and not sources:
        raise ValueError("residency settings require worker event endpoints")
    cue = KVCue(backends, settings=settings, residency=sources or None, on_decision=log)
    return cue, create_app(cue, auth, metrics_token=metrics_token)


async def check(cue, *, cache_metrics=False):
    async with cue:
        if cache_metrics and cue.settings.mode == "off":
            raise ValueError("cache metrics check requires an enabled mode")
        if not await cue.healthy():
            raise ValueError("backend unavailable")
        if cache_metrics:
            for name, backend in cue._backends.items():
                try:
                    sample = await backend.cache_sample()
                except RuntimeError:
                    raise ValueError(f"worker {name}: cannot read /metrics") from None
                if sample is None:
                    raise ValueError(
                        f"worker {name}: no usable cache metrics, check model_name against "
                        "--served-model-name, prefix caching and single-engine prefill counters"
                    )
                if sample.block_size != cue.settings.block_size:
                    raise ValueError(f"worker {name}: cache block_size mismatch")
            print("Cache metrics available on all workers")
        print(f"Ready in {cue.settings.mode} mode")


def main():
    parser = argparse.ArgumentParser(
        prog="kvcue",
        description="Selective KV Cache Prefetching for Long-Context LLM Conversations",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('kvcue')}")
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("demo", help="run a local, in-memory smoke test")
    smoke.add_argument("--mode", choices=("off", "shadow", "smart", "active"), default="smart")
    init = commands.add_parser("init", help="write a new shadow-mode configuration")
    verify = commands.add_parser("check", help="validate service settings and backend health")
    verify.add_argument(
        "--cache-metrics", action="store_true", help="also require usable vLLM turnover metrics"
    )
    serve = commands.add_parser("serve", help="run the trusted application API")
    for action in (init, verify, serve):
        action.add_argument("--config", type=Path, default=Path("kvcue.toml"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            asyncio.run(demo(args.mode))
            return
        if args.command == "init":
            template = files("kvcue").joinpath("default.toml").read_text(encoding="utf-8")
            try:
                with args.config.open("x", encoding="utf-8") as stream:
                    stream.write(template)
            except FileExistsError:
                parser.error("configuration already exists, choose another --config path")
            except OSError:
                parser.error("could not write configuration")
            print(f"Wrote {args.config}. Set KVCUE_APP_TOKEN and check the worker URL and model.")
            return
        cue, app = load_service(args.config)
        if args.command == "check":
            asyncio.run(check(cue, cache_metrics=args.cache_metrics))
            return
        import uvicorn

        if not 1 <= args.port <= 65535:
            parser.error("port must be in [1, 65535]")
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            workers=1,
            access_log=False,
            proxy_headers=False,
            limit_concurrency=64,
            timeout_keep_alive=5,
            timeout_graceful_shutdown=10,
            server_header=False,
        )
    except ValueError as exc:
        parser.error(str(exc))
