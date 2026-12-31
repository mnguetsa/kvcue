"""Test the paired benchmark protocol without a GPU or a network listener."""

import asyncio
import json
import runpy
from collections import Counter
from itertools import combinations, product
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


@pytest.mark.parametrize("length", [512, 1024, 2048, 4096])
def test_sweep_uses_matching_prefixes_and_keeps_order(length):
    pairs = tool["schedule"](8)
    shorter = tool["schedule"](8, length)
    for (a, b, full), (x, y, cut) in zip(pairs, shorter, strict=True):
        assert (a, b) == (x, y)
        assert cut == full[:length]


def test_triplets_balance_both_comparisons_against_one_shared_control():
    arms = ["no_hint", "default", "tuned"]
    block = []
    for n, (first, short, _) in enumerate(tool["schedule"](100, 512), 1):
        order = tool["conditions"](n, first, short, True)
        assert sorted(order) == sorted(arms)
        assert (order.index("tuned") < order.index("no_hint")) == first
        block.append((order, short))
        if n % 4 == 0:
            for a, b in combinations(arms, 2):
                counts = Counter((o.index(a) < o.index(b), s) for o, s in block)
                assert len(counts) == 4
            block.clear()


@pytest.mark.parametrize("warm", [False, True])
def test_short_control_requires_the_expected_admission_and_worker_accounting(warm):
    length = 512
    row = dict(
        hint=True,
        admission="queued" if warm else "short_history",
        target={"cached_tokens": length if warm else 0},
        companion={"cached_tokens": 0},
        computed=length + 514 + int(warm),
        counters=dict(
            hints=1,
            short_history=int(not warm),
            queued=int(warm),
            residency_estimates=int(warm),
            heuristic_checks=0,
            dispatched=int(warm),
            completed=int(warm),
        ),
    )
    tool["verify_arm"](row, length, not warm)
    with pytest.raises(tool["Failed"], match="hint admission"):
        tool["verify_arm"](row, length, warm)
    row["computed"] += 1
    with pytest.raises(tool["Failed"], match="prefill accounting"):
        tool["verify_arm"](row, length, not warm)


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
