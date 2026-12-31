r"""Smoke-test cache reuse on one approved, idle vLLM engine. Sends three completions.

Install kvcue. On a dedicated staging machine, start a single replica, for example
    vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --enable-prefix-caching \
        --enable-prompt-tokens-details --block-size 16
Run python examples/verify_vllm.py after startup. Defaults are VLLM_BASE_URL
http://127.0.0.1:8000 and VLLM_MODEL Qwen/Qwen3-0.6B. Set VLLM_API_KEY if needed.
Use HTTPS for non-loopback origins. The model must accept token IDs up to 1511.
"""

import asyncio
import json
import os

from kvcue import KVCue, Settings, VLLMBackend

PREFIX = tuple(range(1000, 1512))


class ProbeFailed(Exception):
    """Only fixed, non-sensitive diagnostic messages are shown."""


async def verify(transport=None):
    model = os.getenv("VLLM_MODEL", "Qwen/Qwen3-0.6B")
    settings = Settings(
        mode="smart",
        min_history_tokens=len(PREFIX),
        min_missing_tokens=len(PREFIX),
        timeout_seconds=10,
    )
    worker = VLLMBackend(
        os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000"),
        model,
        api_key=os.getenv("VLLM_API_KEY"),
        timeout=10,
        transport=transport,
    )
    async with KVCue({"default": worker}, settings=settings) as cue:
        if not await worker.healthy():
            raise ProbeFailed("Check the direct vLLM origin and /health.")
        handle = cue.register("alpha", PREFIX)
        if cue.hint("alpha", handle, cached_tokens=0, lead_ms=10_000) != "queued":
            raise ProbeFailed("The synthetic cold history was not admitted.")
        await cue.drain()  # Synchronize this isolated check only.
        if cue.metrics("alpha").get("completed") != 1:
            raise ProbeFailed("Warm-up did not complete. Check idle capacity, /metrics and model.")

        # Use the backend's bounded HTTP reader so checks target exactly the same origin.
        for tenant, expected in (("alpha", len(PREFIX)), ("beta", 0)):
            payload = {
                "model": model,
                "prompt": [*PREFIX, 1],  # Different suffix from the zero used by warm().
                "cache_salt": cue.cache_salt(tenant),
                "add_special_tokens": False,
                "max_tokens": 1,
                "temperature": 0,
            }
            body = json.loads(await worker._read("/v1/completions", 64 * 1024, payload))
            usage = body["usage"]
            if (
                "error" in body
                or usage["prompt_tokens"] != len(PREFIX) + 1
                or usage["completion_tokens"] != 1
                or len(body["choices"]) != 1
                or body["choices"][0]["finish_reason"] not in ("length", "stop")
            ):
                raise ProbeFailed("Unexpected demand response or prompt length.")
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if type(cached) is not int:
                raise ProbeFailed(
                    "Missing prompt_tokens_details.cached_tokens. "
                    "Restart vLLM with --enable-prompt-tokens-details."
                )
            if cached != expected:
                if tenant == "beta":
                    raise ProbeFailed("Unexpected cross-tenant reuse. Check cache salt support.")
                raise ProbeFailed("Partial or missed prefix. Check --enable-prefix-caching.")


def main(transport=None):
    try:
        asyncio.run(verify(transport))
    except ProbeFailed as exc:
        print(f"FAIL — {exc}")
        return 1
    except Exception:
        print("FAIL — Check the vLLM origin, credentials, model and response format.")
        return 1
    print(f"PASS — Same tenant reused {len(PREFIX)} tokens. Other tenant reused 0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
