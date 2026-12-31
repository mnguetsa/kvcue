r"""Resume a long chat on a dedicated vLLM worker and measure reuse on two follow-ups.

Install KVCue and run a single staging worker with a chat template, for example
    vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --enable-prefix-caching \
        --enable-prompt-tokens-details --block-size 16 --max-model-len 12288

From the checkout, compare fresh sessions
    python examples/chat_vllm.py
    python examples/chat_vllm.py --mode smart --lead-ms 1000

For automatic estimates, install kvcue[server] and enable KV events on that
worker with topic "kv" and a private IPC socket. Pass the same endpoint here
    python examples/chat_vllm.py --kv-events-endpoint ipc:///private/path/kv.sock

Override VLLM_BASE_URL, VLLM_MODEL or VLLM_API_KEY as needed. Use HTTPS beyond
loopback. Each run sends two real completions. Smart mode may also warm a prefix.
A new tenant salt models a cold start without a cache reset.
placement_at_send reports KVCue's latest selection or null if none is available.
Cached tokens measure reuse. They do not measure latency or prove a speedup.
"""

import argparse
import asyncio
import json
import os

import httpx

from kvcue import KVCue, Settings, VLLMBackend, VLLMEvents


def imported_chat():
    record = "The north bridge was inspected at noon. No repairs were needed.\n"
    return [
        {"role": "user", "content": "Summarize these inspections.\n" + record * 650},
        {"role": "assistant", "content": "The north bridge needed no repairs."},
    ]


async def tokenize(client, model, messages, *, generate):
    response = await client.post(
        "/tokenize",
        json={
            "model": model,
            "messages": messages,
            "add_generation_prompt": generate,
            "add_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    return response.raise_for_status().json()["tokens"]


async def chat(mode, lead_ms, transport=None, *, kv_events_endpoint=None):
    origin = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000")
    model = os.getenv("VLLM_MODEL", "Qwen/Qwen3-0.6B")
    key = os.getenv("VLLM_API_KEY")
    settings = Settings(mode=mode, allowed_hints=("resume", "typing"))
    residency = None
    if kv_events_endpoint is not None:
        residency = {"default": VLLMEvents(kv_events_endpoint, block_size=settings.block_size)}
    worker = VLLMBackend(origin, model, api_key=key, transport=transport)
    decisions = []
    # The gateway owns ordinary inference. KVCue only checks load and prepares prefixes.
    async with (
        KVCue(
            {"default": worker},
            settings=settings,
            residency=residency,
            on_decision=decisions.append,
        ) as cue,
        httpx.AsyncClient(
            base_url=origin.rstrip("/").removesuffix("/v1"),
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=60,
            trust_env=False,
            transport=transport,
        ) as client,
    ):
        tenant = "demo"
        salt = cue.cache_salt(tenant)
        messages = imported_chat()
        # The imported prompt excludes the assistant reply, which templates may reformat.
        history = await tokenize(client, model, messages[:-1], generate=False)

        for event, question in (
            ("resume", "Which bridge was inspected?"),
            ("typing", "At what time?"),
        ):
            decisions.clear()
            handle = cue.register(tenant, history)
            if residency is not None:
                admission = cue.hint(tenant, handle, event=event)
            else:
                # Without events, a fresh salt proves only the first turn is cold.
                estimate = 0 if event == "resume" else None
                admission = cue.hint(
                    tenant, handle, event=event, cached_tokens=estimate, lead_ms=lead_ms
                )
            await asyncio.sleep(lead_ms / 1000)  # Simulated typing, independent of warm-up.
            ready = bool(decisions) and decisions[0]["decision"] == "completed"
            placement = cue.placement(tenant, handle) if residency is not None else None

            messages.append({"role": "user", "content": question})
            prompt = await tokenize(client, model, messages, generate=True)
            response = await client.post(
                "/v1/completions",
                json={
                    "model": model,
                    "prompt": prompt,
                    "cache_salt": salt,
                    "add_special_tokens": False,
                    "temperature": 0,
                    "max_tokens": 32,
                },
            )
            result = response.raise_for_status().json()
            messages.append({"role": "assistant", "content": result["choices"][0]["text"]})
            await cue.drain()  # Collect final diagnostics only after serving the user.
            cue.forget(tenant, handle)

            usage = result["usage"]
            hits = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if type(hits) is not int or not 0 <= hits <= len(prompt):
                raise ValueError
            if usage["prompt_tokens"] != len(prompt):
                raise ValueError
            block = settings.block_size
            shared = 0
            for old, new in zip(history, prompt, strict=False):
                if old != new:
                    break
                shared += 1
            report = {
                "mode": mode,
                "event": event,
                "admission": admission,
                "outcome": decisions[0]["decision"],
                "warm_before_send": ready,
                "registered_tokens": len(history) // block * block,
                "shared_tokens": shared // block * block,
                "prompt_tokens": len(prompt),
                "cached_tokens": hits,
            }
            if residency is not None:
                report["placement_at_send"] = placement
            print(json.dumps(report))
            history = prompt  # Register exactly what this worker just processed.


def main(argv=None, *, transport=None):
    parser = argparse.ArgumentParser(description="Run two chat follow-ups on one vLLM worker.")
    parser.add_argument("--mode", choices=("shadow", "smart", "off"), default="shadow")
    parser.add_argument(
        "--lead-ms",
        type=int,
        default=1000,
        help="Simulated time until Send. Handle-only hints use KVCue's default budget.",
    )
    parser.add_argument(
        "--kv-events-endpoint",
        help="Worker's private ipc:///absolute/path socket (topic kv). Send handle-only hints.",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.lead_ms <= 60000:
        parser.error("--lead-ms must be between 1 and 60000")
    try:
        asyncio.run(
            chat(args.mode, args.lead_ms, transport, kv_events_endpoint=args.kv_events_endpoint)
        )
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, httpx.HTTPError):
        print(
            "Check the worker URL, credentials, chat template and --enable-prompt-tokens-details."
        )
        if args.kv_events_endpoint is not None:
            print("Check the private IPC endpoint and install kvcue[server] for KV events.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
