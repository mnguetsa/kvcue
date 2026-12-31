"""One worker's bounded view of vLLM GPU prefix events, owned by one event loop."""

import hashlib
import struct
import time

_Hash = bytes | int


def _identifier(value: object) -> _Hash:
    # vLLM emits opaque bytes or an unsigned 64-bit ID depending on its config.
    if type(value) is bytes and 0 < len(value) <= 64:
        return value
    if type(value) is int and 0 <= value < 2**64:
        return value
    raise ValueError


def _root(salt: str) -> bytes:
    if type(salt) is not str or not 0 < len(salt) <= 256:
        raise ValueError
    return hashlib.sha256(salt.encode()).digest()


def _extend(parent: bytes, tokens: tuple[int, ...] | list[int]) -> bytes:
    # The digest commits to the salt and every preceding full block. Neither the
    # raw salt nor token IDs need to survive processing the batch.
    if any(type(t) is not int or not 0 <= t < 2**31 for t in tokens):
        raise ValueError
    return hashlib.sha256(parent + struct.pack(f">{len(tokens)}I", *tokens)).digest()


class KVIndex:
    """Track one vLLM publisher. Unknown coverage is distinct from a cache miss."""

    def __init__(
        self, *, block_size: int = 16, max_blocks: int = 65536, stale_seconds: float = 60.0
    ):
        if any(type(v) is not int or v < 1 for v in (block_size, max_blocks)):
            raise ValueError("Block size and index capacity must be positive integers")
        if type(stale_seconds) not in (int, float) or not 0 < stale_seconds < 2**63:
            raise ValueError("Event freshness must be finite and positive")
        self.block_size = block_size
        self._limit = max_blocks
        self._ttl = stale_seconds
        self._blocks: dict[bytes, _Hash | None] = {}
        self._by_id: dict[_Hash, tuple[bytes, int]] = {}  # prefix digest, physical copies
        self.invalidate()

    def invalidate(self) -> None:
        """Discard all evidence, including remembered removals, after a lost feed."""
        self._blocks.clear()
        self._by_id.clear()
        self._complete = False
        self._next: int | None = None
        self._expires = 0.0

    def ingest(self, sequence: int, batch: list) -> None:
        """Apply one decoded vLLM batch. Drop the whole view on malformed input."""
        try:
            if type(sequence) is not int or not 0 <= sequence < 2**64:
                raise ValueError
            if type(batch) is not list or len(batch) != 3:
                raise ValueError
            stamp, events, rank = batch
            if rank is not None and (type(rank) is not int or rank != 0):
                raise ValueError
            if type(stamp) not in (int, float) or not 0 < stamp < 2**63:
                raise ValueError
            age = time.time() - stamp
            if not -1 <= age < self._ttl or type(events) is not list or not events:
                raise ValueError

            now = time.monotonic()
            if self._next is not None and sequence < self._next:
                raise ValueError
            if sequence != self._next or (self._expires and now >= self._expires):
                self.invalidate()
                self._complete = sequence == 0
            self._next = sequence + 1
            for event in events:
                if self._apply(event):
                    self._expires = now + self._ttl - max(age, 0)
        except (KeyError, TypeError, ValueError):
            self.invalidate()

    def _apply(self, event: dict) -> bool:
        if type(event) is not dict:
            raise ValueError
        kind = event["type"]
        if kind == "AllBlocksCleared" and len(event) == 1:
            self._blocks.clear()
            self._by_id.clear()
            self._complete = True
            return True

        if kind not in ("BlockStored", "BlockRemoved"):
            raise ValueError
        if event["medium"] in ("CPU", "STORAGE"):
            return False  # Host/offload activity cannot refresh evidence for the GPU.
        group = event.get("group_idx")
        if (
            event["medium"] != "GPU"
            or (group is not None and (type(group) is not int or group != 0))
            or event.get("locality") not in (None, "LOCAL")
            or event.get("ownership") is not None
        ):
            raise ValueError
        ids = event["block_hashes"]
        if type(ids) is not list or not ids or len(ids) > self._limit:
            raise ValueError
        if kind == "BlockRemoved":
            for value in ids:
                self._remove(_identifier(value))
            return True
        return self._store(event, ids)

    def _remove(self, identifier: _Hash) -> None:
        record = self._by_id.get(identifier)
        if record is None:
            return
        key, copies = record
        if copies > 1:
            self._by_id[identifier] = (key, copies - 1)
            return
        del self._by_id[identifier]
        if self._complete:
            del self._blocks[key]
        else:
            # Even a late subscriber can know a previously seen block left.
            self._blocks[key] = None

    def _store(self, event: dict, ids: list) -> bool:
        size = self.block_size
        tokens = event["token_ids"]
        if (
            type(event["block_size"]) is not int
            or event["block_size"] != size
            or type(tokens) is not list
            or len(tokens) != size * len(ids)
            or event.get("lora_id") is not None
            or event.get("lora_name") is not None
            or event.get("kv_cache_spec_kind") not in (None, "full_attention")
            or event.get("kv_cache_spec_sliding_window") is not None
            or event.get("lookahead_token_ids") is not None
        ):
            raise ValueError

        parent = event["parent_block_hash"]
        extras = event.get("extra_keys")
        if extras is not None and (type(extras) is not list or len(extras) != len(ids)):
            raise ValueError
        if parent is None and extras and all(value is None for value in extras):
            # Explicitly unsalted requests are outside every tenant's namespace.
            key = None
        elif parent is None:
            # vLLM's plain-text salted root has exactly one untagged value.
            if not extras or type(extras[0]) is not list or len(extras[0]) != 1:
                raise ValueError
            key = _root(extras[0][0])
        else:
            record = self._by_id.get(_identifier(parent))
            key = record[0] if record is not None else None
            if key is None:
                self._complete = False  # No trustworthy path to a tenant root.
        if key is None:
            if any(_identifier(value) in self._by_id for value in ids):
                raise ValueError  # An untracked chain must not alias a known ID.
            return False
        remainder = extras[1:] if parent is None else extras
        if remainder and any(value is not None for value in remainder):
            raise ValueError

        for i, value in enumerate(ids):
            identifier = _identifier(value)
            key = _extend(key, tokens[i * size : (i + 1) * size])
            if key not in self._blocks and len(self._blocks) >= self._limit:
                raise ValueError
            previous, copies = self._by_id.get(identifier, (key, 0))
            if previous != key or self._blocks.get(key) not in (None, identifier):
                raise ValueError  # An ambiguous parent cannot authorize a match.
            # Incremental event mode emits one store/remove per physical copy.
            self._by_id[identifier] = (key, copies + 1)
            self._blocks[key] = identifier
        return True

    def estimate(self, token_ids: tuple[int, ...], *, cache_salt: str) -> int | None:
        """Count a contiguous prefix. A partial stream cannot prove an unseen tail cold."""
        if time.monotonic() >= self._expires:
            return None
        size = self.block_size
        length = len(token_ids) // size * size
        if not length:
            return None
        try:
            key = _root(cache_salt)
            for start in range(0, length, size):
                key = _extend(key, token_ids[start : start + size])
                if key not in self._blocks:
                    return start if self._complete else None
                if self._blocks[key] is None:
                    return start
            return length
        except ValueError:
            return None
