"""A cold, run-scoped directory of immutable simulated blocks, shared by all workers."""

from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class Key:
    model: str
    root: str
    path: str  # BLIS file mapper identity including layout, group and chained block hash


@dataclass(frozen=True)
class Block:
    key: Key
    size: int
    writer: str
    client_id: str | None = None


class SharedCache:
    """The directory is authoritative for residency. Only successful reads refresh LRU."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("shared capacity must be positive")
        self.capacity = capacity
        self.used = self.peak = self.evictions = 0
        self.directory: OrderedDict[Key, Block] = OrderedDict()

    def contains(self, key: Key) -> bool:
        return key in self.directory

    def publish(
        self, keys: list[Key], size: int, worker: str, client_id: str | None = None
    ) -> int | None:
        """Publish the complete transfer or reject it. Return newly stored bytes."""
        if size <= 0:
            raise ValueError("block size must be positive")
        unique = dict.fromkeys(keys)
        if len(unique) * size > self.capacity:
            return None
        pending = []
        for key in unique:
            block = self.directory.get(key)
            if block is None:
                pending.append(key)
            elif block.key != key or block.size != size:
                return None
        added = len(pending) * size
        # A duplicate in the same transfer must survive admission of the new blocks.
        if self.used + added > self.capacity:
            victims = []
            free = self.capacity - self.used
            for key, block in self.directory.items():
                if key not in unique:
                    victims.append(key)
                    free += block.size
                    if free >= added:
                        break
            for key in victims:
                self.used -= self.directory.pop(key).size
                self.evictions += 1
        for key in pending:
            self.directory[key] = Block(key, size, worker, client_id)
        self.used += added
        self.peak = max(self.peak, self.used)
        return added

    def read(self, keys: list[Key], size: int, *, corrupt: bool = False) -> tuple[list[Block], str]:
        """Revalidate at transfer completion. A gap invalidates the dependent suffix."""
        loaded = []
        for key in keys:
            block = self.directory.get(key)
            if block is None:
                return loaded, "missing"
            if corrupt:
                # Inject a truncated response into the same validation path as a real mismatch.
                block = Block(block.key, block.size - 1, block.writer)
            if block.key != key or block.size != size:
                self.used -= self.directory.pop(key).size
                return loaded, "invalid"
            self.directory.move_to_end(key)
            loaded.append(block)
        return loaded, "ok"
