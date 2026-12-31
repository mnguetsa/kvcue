"""CPU model of private Trace A histories with fixed per-token service times."""

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import count
from random import Random

from trace_workload import BLOCK, Options, Signal, Turn

POLICIES = ("off", "always", "selective", "timer")
# Round approximations from the idle A100 history probe and private-cache pilot.
BASE_MS, FINISH_MS = 74, 6


class PrefixCache:
    """LRU of complete blocks. Consecutive blocks touched together form a span."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.sizes = OrderedDict()

    def lookup(self, spans):
        hit = 0
        for key, size in spans:
            cached = self.sizes.get(key, 0)
            hit += cached
            if cached < size:
                break
        return hit

    def publish(self, spans, output_key=None, output=0):
        # Release suffix first so an eviction retains a usable prefix.
        if output >= BLOCK:
            self._touch(output_key, output // BLOCK * BLOCK)
        for key, size in reversed(spans):
            self._touch(key, size)
        while self.used > self.capacity:
            key, size = self.sizes.popitem(last=False)
            trim = min(size, self.used - self.capacity)
            self.used -= trim
            if trim < size:
                self.sizes[key] = size - trim
                self.sizes.move_to_end(key, last=False)

    def _touch(self, key, size):
        self.used += size - self.sizes.pop(key, 0)
        self.sizes[key] = size


@dataclass(slots=True)
class Replay:
    ttft: list[float]
    hits: list[int]
    finished: list[float]
    costs: Counter
    signals: Counter
    ready: dict[int, float]


def run(turns: list[Turn], opt: Options, hints: list[Signal], policy: str) -> Replay:
    """Use a fixed session placement and eight FCFS slots per worker by default."""
    if policy not in POLICIES:
        raise ValueError("unknown replay policy")
    n = len(turns)
    result = Replay([0.0] * n, [0] * n, [-1.0] * n, Counter(), Counter(), {})
    costs, stats = result.costs, result.signals
    caches = [PrefixCache(opt.capacity) for _ in range(opt.workers)]
    queues = [deque() for _ in caches]
    active = [0] * opt.workers
    placement = Random(f"trace-a:{opt.seed}")
    worker = {t.root: placement.randrange(opt.workers) for t in turns if t.parent == -1}
    latest = {}
    warming = set()
    busy_clients = set()
    if policy == "timer":
        # A fixed timeout after an observed submission, cancelled on the next turn.
        hints = [
            Signal(turn.at + 110_000, i, None, "timer")
            for i, turn in enumerate(turns)
            if turn.at + 110_000 <= turns[-1].at
        ]
    serial = count()
    # Finish first on ties. Arrivals precede any speculation at the same instant.
    events = [(r.at, 1, next(serial), i) for i, r in enumerate(turns)]
    events.extend((h.at, 2, next(serial), h) for h in hints)
    heapify(events)

    def start(at, node, i, signal):
        t = turns[i]
        active[node] += 1
        hit = caches[node].lookup(t.spans)
        if signal is None:
            extra = t.prompt - hit
            output = t.output
            result.hits[i] = hit
            costs["demand_prefill"] += extra
        else:
            extra = t.prompt // BLOCK * BLOCK + 1 - hit
            output = 1
            costs["warm_prefill"] += extra
            costs[signal.kind + "_prefill"] += extra
        first = BASE_MS + opt.ms_per_prompt * extra
        duration = first + FINISH_MS + (output - 1) * opt.ms_per_output
        costs["slot_ms"] += duration
        if signal is None:
            result.ttft[i] = at - t.at + first
        else:
            costs["warm_slot_ms"] += duration
        heappush(events, (at + duration, 0, next(serial), (node, i, signal)))

    while events:
        at, kind, _, payload = heappop(events)
        if kind == 0:
            node, i, signal = payload
            t = turns[i]
            active[node] -= 1
            if signal is None:
                # Decode consumes space but only known full prompt blocks can be reused.
                caches[node].publish(t.spans, -i - 1, t.output)
                result.finished[i] = at
            else:
                caches[node].publish(t.spans)
                if policy != "always":
                    warming.remove(node)
                    busy_clients.remove(t.root % opt.clients)
                if signal.kind == "correct":
                    result.ready[signal.target] = at
            if queues[node]:
                start(at, node, *queues[node].popleft())
            continue

        signal = payload if kind == 2 else None
        i = signal.source if signal else payload
        t = turns[i]
        node = worker[t.root]
        if signal is None:
            latest[t.root] = i
        else:
            stats["received"] += 1
            stats[signal.kind] += 1
            if latest.get(t.root) != i or result.finished[i] < 0:
                stats["unavailable"] += 1
                continue
            missing = t.prompt // BLOCK * BLOCK - caches[node].lookup(t.spans)
            if signal.kind == "correct":
                stats["known_correct"] += 1
                stats["correct_missing_4096"] += missing >= 4096
                stats["correct_missing_7680"] += missing >= 7680
            if policy == "off":
                continue
            # Admission uses only the referenced past turn, current queue and cache.
            if policy != "always":
                if missing < opt.min_missing:
                    stats["short_or_cached"] += 1
                    continue
                client = t.root % opt.clients
                if active[node] >= opt.slots - 1 or node in warming or client in busy_clients:
                    stats["busy"] += 1
                    continue
                warming.add(node)
                busy_clients.add(client)
            stats["sent"] += 1
            stats["sent_" + signal.kind] += 1

        if active[node] == opt.slots:
            queues[node].append((i, signal))
        else:
            start(at, node, i, signal)

    if min(result.finished) < 0 or any(active) or any(queues) or warming or busy_clients:
        raise RuntimeError("incomplete replay")
    return result
