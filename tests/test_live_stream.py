"""Test the paired benchmark protocol without a GPU or a network listener."""

import asyncio
import json
import runpy
from collections import Counter
from itertools import product
from pathlib import Path
from time import monotonic

import httpx
import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "tools/live_stream.py"))


def test_reproducible_counterbalanced_schedule():
    combinations = Counter(product((False, True), repeat=2))
    order = []
    histories = set()
    for trial, repeat in zip(tool["schedule"](100), tool["schedule"](100), strict=True):
        assert trial == repeat
        first, short, history = trial
        assert len(history) == 7680
        histories.add(tuple(history[:16]))
        order.append((first, short))
        if len(order) % 4 == 0:
            assert Counter(order[-4:]) == combinations
    assert len(order) == len(histories) == 100


def simulated_send(frames):
    def respond(request):
        body = json.loads(request.content)
        assert body["stream_options"] == {"include_usage": True}
        assert body["prompt"] == [10, 11]
        return httpx.Response(200, text="".join(f"data: {frame}\n\n" for frame in frames))

    async def send():
        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(respond)
        ) as client:
            prepared = tool["prepare_stream"]([10, 11], "synthetic")
            return await tool["stream"](client, prepared, monotonic())

    return asyncio.run(send())


TEXT = '{"choices":[{"text":"answer"}]}'
USAGE = json.dumps(
    dict(
        choices=[],
        usage=dict(
            prompt_tokens=2,
            completion_tokens=16,
            prompt_tokens_details=dict(cached_tokens=0),
        ),
    )
)


def test_stream_requires_visible_text_and_usage():
    row = simulated_send(['{"choices":[{"text":""}]}', TEXT, USAGE, "[DONE]"])
    assert row["cached_tokens"] == 0
    assert row["ttft_ms"] >= row["dispatch_lag_ms"] >= 0


@pytest.mark.parametrize(
    "frames",
    [
        [TEXT, USAGE],
        [TEXT, USAGE, "[DONE]", TEXT],
        [TEXT, "[DONE]"],
        ['{"choices":[{"text":""}]}', USAGE, "[DONE]"],
    ],
)
def test_malformed_stream_cannot_contribute_a_timing(frames):
    with pytest.raises(tool["Failed"]):
        simulated_send(frames)
