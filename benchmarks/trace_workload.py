"""Private, growing histories and synthetic typing signals for Alibaba Trace A."""

import json
import math
from array import array
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

BLOCK = 16


@dataclass(frozen=True, slots=True)
class Turn:
    at: float  # milliseconds from start of trace
    parent: int  # earlier row index, or -1
    root: int
    prompt: int
    output: int
    # (turn that introduced the run of complete blocks, token count)
    spans: tuple[tuple[int, int], ...]


def load(path: Path) -> list[Turn]:
    """Accept the linear, append-only full-block chains verified in Trace A only."""
    indices, last = {}, {}
    turns = []
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            key, prev = row["chat_id"], row["parent_chat_id"]
            n, out = row["input_length"], row["output_length"]
            if type(row["timestamp"]) not in (int, float):
                raise ValueError(f"invalid Trace A timestamp at row {i}")
            at = round(row["timestamp"] * 1000, 6)
            blocks = row["hash_ids"]
            if (
                any(type(v) is not int for v in (key, prev, n, out))
                or key < 0
                or key in indices
                or n < 1
                or out < 1
                or not math.isfinite(at)
                or at < (turns[-1].at if turns else 0)
                or len(blocks) != (n + BLOCK - 1) // BLOCK
            ):
                raise ValueError(f"invalid Trace A row {i}")
            # Never include the incomplete final block or speculate on output IDs.
            whole = array("Q", blocks[: n // BLOCK])
            root, parent, inherited, spans = i, -1, 0, ()
            if prev != -1:
                if prev not in last:
                    raise ValueError(f"unknown or branching parent at row {i}")
                old = last.pop(prev)
                parent = indices[prev]
                ancestor = turns[parent]
                if whole[: len(old)] != old or ancestor.at >= at:
                    raise ValueError(f"non-growing or noncausal chain at row {i}")
                root, inherited, spans = ancestor.root, len(old), ancestor.spans
            if len(whole) > inherited:
                spans += ((i, (len(whole) - inherited) * BLOCK),)
            turns.append(Turn(at, parent, root, n, out, spans))
            indices[key], last[key] = i, whole
    if not turns:
        raise ValueError("empty trace")
    return turns


def history_size(turns, turn):
    if turn.parent < 0:
        return 0
    return turns[turn.parent].prompt // BLOCK * BLOCK


@dataclass(frozen=True, slots=True)
class Options:
    clients: int = 100
    workers: int = 16
    slots: int = 8
    capacity: int = 225280  # tokens per worker
    accuracy: float = 0.9
    abandonment: float = 0.1
    lead_ms: int = 1000
    min_missing: int = 4096
    ms_per_prompt: float = 0.015
    ms_per_output: float = 22
    seed: int = 67

    def __post_init__(self):
        if not (0 <= self.accuracy <= 1 and 0 <= self.abandonment <= 0.5):
            raise ValueError("invalid signal probabilities")
        if min(self.workers, self.clients, self.slots, self.lead_ms, self.min_missing) < 1:
            raise ValueError("nonpositive replay setting")
        if self.ms_per_prompt <= 0 or self.ms_per_output <= 0:
            raise ValueError("nonpositive service rate")
        if self.capacity < BLOCK or self.capacity % BLOCK:
            raise ValueError("cache capacity must be a positive number of blocks")


@dataclass(frozen=True, slots=True)
class Signal:
    at: float
    source: int
    # Correlation and quality are for scoring only, never for admission.
    target: int | None
    kind: str


def signals(turns: list[Turn], opt: Options) -> list[Signal]:
    """Synthesize client events separately from the simulator, keeping demand intact."""
    rng = Random(opt.seed)
    result = []
    # The client may have several private conversations. A wrong signal
    # references the most recently submitted other conversation of that client.
    recent = defaultdict(list)
    prior = 0
    for i, t in enumerate(turns):
        draw = rng.random()
        at = t.at - opt.lead_ms
        if t.parent < 0 or (i + 1) % 7 == 0 or turns[t.parent].at >= at:
            continue
        while prior < i and turns[prior].at < at:
            root = turns[prior].root
            bucket = recent[root % opt.clients]
            bucket[:] = [prior] + [j for j in bucket if turns[j].root != root][:1]
            prior += 1
        if draw < opt.accuracy:
            result.append(Signal(at, t.parent, i, "correct"))
        else:
            other = next((j for j in recent[t.root % opt.clients] if turns[j].root != t.root), None)
            if other is not None:
                result.append(Signal(at, other, i, "wrong"))
    # Extra typing starts that do not lead to a linked send. An unrelated later
    # request can still benefit incidentally. Never delete or reschedule demand.
    extra = round(len(result) * opt.abandonment / (1 - opt.abandonment))
    times = [t.at for t in turns]
    for _ in range(extra):
        at = rng.uniform(times[0], times[-1])
        stop = bisect_left(times, at)
        if stop:
            result.append(Signal(at, rng.randrange(stop), None, "abandoned"))
    return sorted(result, key=lambda event: event.at)
