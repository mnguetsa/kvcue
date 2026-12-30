"""Portable framing and identity checks independent of model dependencies."""

from dataclasses import replace

import pytest

from kvcue.validation.transport import Identity, pack, unpack

IDENTITY = Identity("test-model", "rev-1", "float32", "private:a", (123456, 0, 789), 2, 4, 8)
PAYLOAD = b"\x00tensor bytes\xff"


def test_round_trip_omits_raw_metadata():
    data = pack(IDENTITY, PAYLOAD)
    assert data == pack(replace(IDENTITY), PAYLOAD)
    assert unpack(replace(IDENTITY), data) == PAYLOAD
    assert b"123456" not in data and b"private:a" not in data


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other-model"},
        {"revision": "rev-2"},
        {"scope": "private:b"},
        {"scope": "public"},
        {"dtype": "float16"},
        {"prefix": (789, 0, 123456)},
        {"prefix": (123456, 0)},
        {"layers": 1},
        {"kv_heads": 2},
        {"head_dim": 4},
    ],
)
def test_incompatible_identity(change):
    with pytest.raises(ValueError, match="identity"):
        unpack(replace(IDENTITY, **change), pack(IDENTITY, PAYLOAD))


@pytest.mark.parametrize(
    "change",
    [{"prefix": ()}, {"prefix": (-1,)}, {"prefix": (True,)}, {"scope": " "}, {"layers": 0}],
)
def test_invalid_identity(change):
    with pytest.raises(ValueError):
        replace(IDENTITY, **change)


def test_rejects_malformed_frames_and_empty_payloads():
    with pytest.raises(ValueError):
        pack(IDENTITY, b"")
    data = pack(IDENTITY, PAYLOAD)
    for bad in (b"", data[:4], data[:-1], data + b"x", data + data):
        with pytest.raises(ValueError):
            unpack(IDENTITY, bad)
    for i in range(len(data)):
        damaged = data[:i] + bytes([data[i] ^ 1]) + data[i + 1 :]
        with pytest.raises(ValueError):
            unpack(IDENTITY, damaged)
