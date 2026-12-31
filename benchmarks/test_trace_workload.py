"""Synthetic Trace A chains and typing events. No public trace download required."""

import json

import pytest
from trace_workload import Options, Signal, history_size, load, signals


def row(key, at, parent=-1, blocks=(10,), size=None):
    return dict(
        chat_id=key,
        parent_chat_id=parent,
        input_length=16 * len(blocks) if size is None else size,
        output_length=3,
        timestamp=at,
        hash_ids=blocks,
    )


def read(tmp_path, *rows):
    path = tmp_path / "synthetic.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return load(path)


def test_only_complete_parent_blocks_are_inherited_within_one_root(tmp_path):
    turns = read(
        tmp_path,
        row(90, 0, blocks=(10, 99), size=17),
        row(80, 0, blocks=(10, 99), size=17),
        row(40, 1, 90, (10, 11, 12, 88), 50),
        row(20, 1.25, 40, (10, 11, 12, 13)),
    )
    assert turns[0].spans == ((0, 16),)
    assert turns[1].spans == ((1, 16),)
    assert turns[3].at == 1250
    assert (turns[3].root, turns[3].parent) == (0, 2)
    assert turns[3].spans == ((0, 16), (2, 32), (3, 16))
    assert [history_size(turns, t) for t in turns] == [0, 0, 16, 48]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [row(3, 0, size=17)],
        [row(3, 0, 7)],
        [row(3, 0), row(3, 1)],
        [row(3, 1), row(4, 0)],
        [row(3, 1), row(4, 1, 3, (10, 11))],
        [row(3, 0), row(4, 1, 3, (10, 11)), row(5, 2, 3, (10, 12))],
        [row(3, 0), row(4, 1, 3, (9, 11))],
    ],
)
def test_invalid_or_branching_trace(tmp_path, rows):
    with pytest.raises(ValueError):
        read(tmp_path, *rows)


def test_typing_needs_strict_headroom_and_skips_every_seventh_turn(tmp_path):
    times = (0, 0.75, 1.75, 2.751, 4, 6, 8, 10)
    turns = read(tmp_path, *(row(i, t, i - 1, tuple(range(i + 1))) for i, t in enumerate(times)))
    events = signals(turns, Options(accuracy=1, abandonment=0, lead_ms=1000))
    assert [s.target for s in events] == [3, 4, 5, 7]
    for event in events:
        child = turns[event.target]
        assert event == Signal(child.at - 1000, child.parent, event.target, "correct")
        assert turns[event.source].at < event.at


def test_wrong_signal_uses_latest_other_history_known_to_this_client_at_hint_time(tmp_path):
    turns = read(
        tmp_path,
        row(11, 0),
        row(12, 1),
        row(13, 2),
        row(14, 3, 13, (10, 11)),
        row(15, 3.5),
        row(16, 4, 11, (10, 12)),
    )
    # The second conversation belongs to another client. Rows 3 and 4 are too late.
    assert signals(turns, Options(clients=2, accuracy=0, abandonment=0)) == [
        Signal(3000, 2, 5, "wrong")
    ]
    assert not signals(turns, Options(clients=10, accuracy=0, abandonment=0))


def test_abandonment_adds_unlinked_starts_without_changing_demand(tmp_path):
    turns = read(tmp_path, *(row(i, i * 2, i - 1, tuple(range(i + 1))) for i in range(6)))
    original = turns.copy()
    linked = signals(turns, Options(accuracy=1, abandonment=0))
    opt = Options(accuracy=1, abandonment=0.5)
    events = signals(turns, opt)
    assert events == signals(turns, opt) == sorted(events, key=lambda e: e.at)
    assert turns == original
    assert [s for s in events if s.target is not None] == linked
    assert [s.kind for s in events if s.target is None] == ["abandoned"] * len(linked)
    assert all(turns[s.source].at < s.at for s in events)
