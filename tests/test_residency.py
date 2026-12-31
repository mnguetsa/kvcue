"""One vLLM publisher per index. Test decoded MessagePack, with no external engine."""

import time

import pytest

from kvcue.residency import KVIndex

TOKENS = (17, 18, 19, 20)
SALT = "private-salt"
CLEAR = {"type": "AllBlocksCleared"}


def store(**changes):
    return {
        "type": "BlockStored",
        "block_hashes": [b"first", 2**64 - 1],
        "parent_block_hash": None,
        "token_ids": list(TOKENS),
        "block_size": 2,
        "medium": "GPU",
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
        "extra_keys": [[SALT], None],
        **changes,
    }


def remove(*hashes):
    return {"type": "BlockRemoved", "medium": "GPU", "block_hashes": list(hashes)}


def batch(*events):
    return [time.time(), list(events), 0]


def test_contiguous_blocks_with_salted_root_and_parent_linked_suffix():
    index = KVIndex(block_size=2)
    assert index.estimate(TOKENS, cache_salt=SALT) is None
    index.ingest(0, batch(store()))
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    assert index.estimate(TOKENS, cache_salt="other-tenant") == 0
    assert index.estimate((17, 18, 19, 9), cache_salt=SALT) == 2
    assert index.estimate((17, 0, 19, 20), cache_salt=SALT) == 0
    suffix = store(
        parent_block_hash=2**64 - 1, block_hashes=[0], token_ids=[5, 6], extra_keys=[None]
    )
    index.ingest(1, batch(suffix))
    extended = (*TOKENS, 5, 6, 7)
    assert index.estimate(extended, cache_salt=SALT) == 6
    index.ingest(2, batch(remove(2**64 - 1)))
    assert index.estimate(extended, cache_salt=SALT) == 2
    index.ingest(3, batch(CLEAR))
    assert index.estimate(extended, cache_salt=SALT) == 0
    index.invalidate()
    assert index.estimate(extended, cache_salt=SALT) is None


def test_late_subscriber_tracks_observed_blocks_and_evictions_only():
    index = KVIndex(block_size=2)
    index.ingest(90, batch(store()))
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    assert index.estimate(TOKENS, cache_salt="other-tenant") is None
    assert index.estimate((*TOKENS, 5, 6), cache_salt=SALT) is None
    index.ingest(91, batch(remove(2**64 - 1)))
    assert index.estimate(TOKENS, cache_salt=SALT) == 2
    index.ingest(92, batch(remove(b"first")))
    assert index.estimate(TOKENS, cache_salt=SALT) == 0
    index.ingest(93, batch(store()))
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    index.ingest(94, batch(CLEAR))
    assert index.estimate(TOKENS, cache_salt="other-tenant") == 0


def test_lost_or_reordered_frames_forget_earlier_coverage():
    index = KVIndex(block_size=2)
    index.ingest(0, batch(store()))
    index.ingest(2, batch(remove(2**64 - 1)))
    assert index.estimate(TOKENS, cache_salt=SALT) is None
    index.ingest(3, batch(store()))
    index.ingest(3, batch(CLEAR))  # Duplicate sequence is not an authoritative reset.
    assert index.estimate(TOKENS, cache_salt=SALT) is None
    index.ingest(4, batch(CLEAR, store()))
    assert index.estimate(TOKENS, cache_salt=SALT) == 4


def test_suffix_is_never_reused_without_its_parent():
    index = KVIndex(block_size=2)
    index.ingest(0, batch(store()))
    orphan = store(parent_block_hash=123, block_hashes=[99], token_ids=[5, 6], extra_keys=[None])
    index.ingest(1, batch(orphan))
    assert index.estimate((*TOKENS, 5, 6), cache_salt=SALT) is None
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    index.ingest(2, batch(dict(orphan, block_hashes=[b"first"])))
    assert index.estimate(TOKENS, cache_salt=SALT) is None


def test_bounded_index_cannot_mistake_untracked_blocks_for_a_miss():
    index = KVIndex(block_size=2, max_blocks=2)
    index.ingest(0, batch(store()))
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    other = store(block_hashes=[7, 8], extra_keys=[["other"], None])
    index.ingest(1, batch(other))
    assert index.estimate(TOKENS, cache_salt=SALT) is None
    assert index.estimate(TOKENS, cache_salt="other") is None


def test_duplicate_blocks_survive_until_last_physical_copy_is_removed():
    index = KVIndex(block_size=2, max_blocks=2)
    index.ingest(0, batch(store(), store()))
    index.ingest(1, batch(remove(b"first", 2**64 - 1)))
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    index.ingest(2, batch(remove(b"first")))
    assert index.estimate(TOKENS, cache_salt=SALT) == 0


def test_unsalted_workload_never_matches_or_displaces_salted_evidence():
    index = KVIndex(block_size=2)
    unsalted = store(block_hashes=[44, 45], extra_keys=[None, None])
    index.ingest(0, batch(unsalted))
    assert index.estimate(TOKENS, cache_salt=SALT) is None
    index.ingest(1, batch(store(), unsalted))
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    index.ingest(2, batch(store(extra_keys=[None, None])))  # Conflicting opaque IDs
    assert index.estimate(TOKENS, cache_salt=SALT) is None


def test_event_time_and_idle_expiry(monkeypatch):
    index = KVIndex(block_size=2, stale_seconds=5)
    tick = 0.0
    monkeypatch.setattr(time, "time", lambda: 100.0)
    monkeypatch.setattr(time, "monotonic", lambda: tick)
    index.ingest(0, [97, [store()], None])
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    tick = 1.5
    index.ingest(1, batch(store(medium="CPU"), store(medium="STORAGE")))
    assert index.estimate(TOKENS, cache_salt=SALT) == 4
    tick = 2.0
    assert index.estimate(TOKENS, cache_salt=SALT) is None
    for stale in (40, 200, float("nan"), True):
        index.ingest(0, [stale, [store()], 0])
        assert index.estimate(TOKENS, cache_salt=SALT) is None


@pytest.mark.parametrize(
    "change",
    [
        {"extra_keys": None},  # Unsalted root
        {"extra_keys": [[SALT, ["media", 0]], None]},
        {"extra_keys": [[SALT], ["injected"]]},
        {"block_size": 4},
        {"block_hashes": [b"first", b"first"]},
        {"block_hashes": [b"first", -1]},
        {"token_ids": [1, 2, 3]},
        {"token_ids": [17, 18, 19, False]},
        {"lora_name": SALT},
        {"group_idx": 1},
        {"locality": "REMOTE"},
        {"kv_cache_spec_kind": "sliding_window"},
        {"kv_cache_spec_sliding_window": 32},
        {"lookahead_token_ids": [[4], [5]]},
        {"type": "Unrecognized"},
    ],
)
def test_incompatible_or_ambiguous_stores_produce_unknown(change):
    index = KVIndex(block_size=2)
    index.ingest(0, batch(store(**change)))
    assert index.estimate(TOKENS, cache_salt=SALT) is None


@pytest.mark.parametrize(
    ("sequence", "payload"),
    [
        (True, batch(store())),
        (-1, batch(store())),
        (1, [time.time(), [CLEAR], 1]),
        (1, [time.time(), [CLEAR], False]),
        (1, batch(CLEAR, {})),
        (1, batch({"type": "AllBlocksCleared", "medium": "CPU"})),
        (1, batch(remove(True))),
        (1, batch(store(token_ids=[0, 0, 0, 0]))),  # Same IDs, different content
        (1, batch(store(block_hashes=[4, 5]))),  # Same content, different IDs
    ],
)
def test_invalid_batch_also_drops_prior_evidence(sequence, payload):
    index = KVIndex(block_size=2)
    index.ingest(0, batch(store()))
    index.ingest(sequence, payload)
    assert index.estimate(TOKENS, cache_salt=SALT) is None
