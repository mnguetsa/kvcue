"""Run two offline workers, or pass --live-shadow to check two vLLM metrics endpoints.

Live mode requires VLLM_A_URL, VLLM_B_URL and VLLM_MODEL. Supply VLLM_A_API_KEY
and VLLM_B_API_KEY if needed. No live prompts or generation requests are sent.
"""

import argparse
import asyncio
import os

from kvcue import KVCue, Settings, VLLMBackend


class DemoWorker:
    def __init__(self):
        self.occupied = False
        self.warmups = 0

    async def busy(self):
        return self.occupied

    async def warm(self, token_ids, *, cache_salt):
        self.warmups += 1

    async def healthy(self):
        return True

    async def aclose(self):
        pass


async def run(live_shadow, *, transport=None):
    if live_shadow:
        workers = {
            f"worker_{name.lower()}": VLLMBackend(
                os.environ[f"VLLM_{name}_URL"],
                os.environ["VLLM_MODEL"],
                api_key=os.getenv(f"VLLM_{name}_API_KEY"),
                transport=transport,
            )
            for name in ("A", "B")
        }
    else:
        workers = {"worker_a": DemoWorker(), "worker_b": DemoWorker()}

    settings = Settings(mode="shadow" if live_shadow else "smart")
    decisions = []
    async with KVCue(workers, settings=settings, on_decision=decisions.append) as cue:

        async def try_hint(target, token):
            # Each synthetic history is cold. In a gateway use the target's cache estimate.
            handle = cue.register("demo", [token] * 7680, worker=target)
            admission = cue.hint("demo", handle, cached_tokens=0)
            # Send normal inference independently to target with cue.cache_salt("demo").
            await cue.drain()  # Serialize this diagnostic so each outcome has a clear target.
            outcome = decisions.pop()["decision"]
            print(f"worker={target} admission={admission} outcome={outcome}")
            cue.forget("demo", handle)

        await try_hint("worker_a", 1)
        await try_hint("worker_b", 2)
        if not live_shadow:
            # Even with B idle, a hint registered on busy A stays on A.
            a, b = workers["worker_a"], workers["worker_b"]
            a.occupied = True
            await try_hint("worker_a", 3)
            print(f"warmups worker_a={a.warmups} worker_b={b.warmups}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live-shadow", action="store_true", help="Read /metrics on A and B")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.live_shadow))
    except (KeyError, ValueError):
        parser.error("Check VLLM_A_URL, VLLM_B_URL, VLLM_MODEL and optional API keys.")
