"""Shared KV storage and adapter contracts, independent of BLIS."""

from dataclasses import replace

import pytest

from kvcue.adapters.blis_storage import MIB, SharedConfig, StorageBridge
from kvcue.cache.shared import Key, SharedCache

A, B, C = (Key("model", "root", name) for name in "abc")


def test_atomic_admission_and_duplicate_publication_preserve_the_producer():
    store = SharedCache(8)
    assert store.publish([A, B], 4, "w0") == 8
    assert store.publish([B, B], 4, "w1") == 0
    assert store.publish([A, B, C], 4, "w1") is None
    assert not store.contains(C)
    assert store.publish([A, C], 4, "w1") == 4
    assert not store.contains(B)
    blocks, status = store.read([A, C], 4)
    assert status == "ok" and [b.writer for b in blocks] == ["w0", "w1"]
    assert store.evictions == 1
    assert store.used == store.peak == store.capacity


def test_lookup_does_not_pin_a_block_and_a_gap_stops_a_prefix_read():
    store = SharedCache(8)
    store.publish([A, B], 4, "w0")
    store.read([A], 4)
    assert store.contains(B)
    store.publish([C], 4, "w1")
    blocks, status = store.read([A, B, C], 4)
    assert status == "missing"
    assert [b.key for b in blocks] == [A]
    assert store.used == 8


def test_wrong_model_root_size_and_stale_identity_cannot_hit():
    store = SharedCache(8)
    store.publish([A], 4, "w0")
    assert not store.contains(replace(A, model="other"))
    assert not store.contains(replace(A, root="other"))
    assert store.read([A], 8) == ([], "invalid")
    assert store.used == 0
    store.publish([A], 4, "w0")
    store.directory[A] = replace(store.directory[A], key=B)
    assert store.read([A], 4) == ([], "invalid")
    assert not store.contains(A)


def test_storage_job_counts_charge_attempts_and_separate_publishers():
    bridge = StorageBridge(SharedConfig(shared_mib=2))
    job = dict(
        model="m",
        root="/a",
        block_bytes=MIB,
        now_us=20,
        submitted_us=10,
        worker="w0",
        chunks=1,
        keys=["k0"],
        op="store",
    )
    bridge.handle(job)
    bridge.handle({**job, "worker": "w1", "keys": ["k1"]})
    reply, _ = bridge.handle({**job, "op": "lookup", "keys": ["k0", "k1", "k2"]})
    assert reply == {"present": [True, True, False]}
    reply, event = bridge.handle({**job, "op": "read", "chunks": 3, "keys": ["k0", "k1", "k2"]})
    assert reply == {"accepted": 2}
    assert event["source_blocks"] == {"w0": 1, "w1": 1}
    assert bridge.counts["read_bytes"] == 3 * MIB
    assert bridge.counts["loaded_bytes"] == 2 * MIB
    assert bridge.counts["cross_worker_bytes"] == MIB
    assert bridge.counts["read_job_us"] == 10
    assert bridge.counts["missing_reads"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shared_mib": 0},
        {"host_mib": -1},
        {"device": "unknown"},
        {"fault": "unknown"},
    ],
)
def test_invalid_shared_config(kwargs):
    with pytest.raises(ValueError):
        SharedConfig(**kwargs)
