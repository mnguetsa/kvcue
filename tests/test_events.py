"""Verify the vLLM three-frame protocol over real, temporary ZeroMQ IPC sockets."""

import asyncio
import time
from tempfile import TemporaryDirectory

import msgspec
import pytest
import zmq.asyncio

from kvcue.events import VLLMEvents

TOKENS = (17,) * 16
STORE = {
    "type": "BlockStored",
    "block_hashes": [123],
    "parent_block_hash": None,
    "token_ids": TOKENS,
    "block_size": 16,
    "medium": "GPU",
    "extra_keys": [["tenant-salt"]],
}


def frames(sequence, *events, topic=b"kv"):
    payload = msgspec.msgpack.encode([time.time(), events, 0])
    return [topic, sequence.to_bytes(8, "big"), payload]


async def expect(listener, count):
    async with asyncio.timeout(3):
        while listener.estimate(TOKENS, cache_salt="tenant-salt") != count:
            await asyncio.sleep(0.005)


def test_ipc_frames_and_bad_payloads():
    async def run(endpoint):
        listener = VLLMEvents(endpoint)
        with zmq.asyncio.Context.instance().socket(zmq.XPUB) as pub:
            pub.bind(endpoint)
            try:
                await listener.start()
                await listener.start()
                # XPUB acknowledges a live subscription without arbitrary startup sleeps.
                assert await asyncio.wait_for(pub.recv(), 3) == b"\x01kv"
                await pub.send_multipart(frames(0, STORE))
                await expect(listener, 16)

                await pub.send_multipart([b"kv-more", b"malformed"])  # Different topic.
                remove = {"type": "BlockRemoved", "medium": "GPU", "block_hashes": [123]}
                await pub.send_multipart(frames(1, remove))
                await expect(listener, 0)

                await pub.send_multipart([b"kv", (2).to_bytes(8, "big"), b"\xc1"])
                await expect(listener, None)
                await pub.send_multipart(frames(3, {"type": "AllBlocksCleared"}, STORE))
                await expect(listener, 16)
                await pub.send_multipart([b"kv", b"short", b""])
                await expect(listener, None)

                await pub.send_multipart(frames(4, {"type": "AllBlocksCleared"}, STORE))
                await expect(listener, 16)
                await pub.send_multipart([*frames(5, STORE), b"extra"])
                await expect(listener, None)
            finally:
                await listener.aclose()
                await listener.aclose()
        with pytest.raises(RuntimeError):
            await listener.start()

    with TemporaryDirectory() as directory:
        asyncio.run(run(f"ipc://{directory}/worker"))


def test_publisher_loss_invalidates_estimates_before_staleness_timeout():
    async def run(endpoint):
        listener = VLLMEvents(endpoint, topic="")
        try:
            await listener.start()
            with zmq.asyncio.Context.instance().socket(zmq.XPUB) as pub:
                pub.bind(endpoint)
                assert await asyncio.wait_for(pub.recv(), 3) == b"\x01"
                await pub.send_multipart(frames(0, STORE, topic=b""))
                await expect(listener, 16)
            await expect(listener, None)
            # A fresh publisher starts at sequence zero after a restart.
            with zmq.asyncio.Context.instance().socket(zmq.XPUB) as pub:
                pub.bind(endpoint)
                assert await asyncio.wait_for(pub.recv(), 3) == b"\x01"
                await pub.send_multipart(frames(0, {"type": "AllBlocksCleared"}, topic=b""))
                await expect(listener, 0)
        finally:
            await listener.aclose()
        assert listener.estimate(TOKENS, cache_salt="tenant-salt") is None

    with TemporaryDirectory() as directory:
        asyncio.run(run(f"ipc://{directory}/worker"))


@pytest.mark.parametrize(
    "endpoint",
    [
        "tcp://*:5557",
        "ipc://relative",
        "ipc:///",
        "ipc:///a\x00b",
        "ipc:///" + "a" * 256,
        "ipc:///a/./b",
        "ipc:///a/../b",
        "ipc:///a//b",
    ],
)
def test_requires_private_ipc_address(endpoint):
    with pytest.raises(ValueError):
        VLLMEvents(endpoint)
