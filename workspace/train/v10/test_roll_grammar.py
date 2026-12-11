"""Unit tests for roll grammar repair."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import NOTE_TO_IDX
from train.v10.roll_grammar import repair_roll_spans

REST = NOTE_TO_IDX["REST"]
DON = NOTE_TO_IDX["DON"]
ROLL = NOTE_TO_IDX["ROLL_START"]
END = NOTE_TO_IDX["ROLL_END"]


def test_hit_inside_roll_becomes_sustain():
    seq = [REST, ROLL, ROLL, DON, ROLL, END, REST]
    out = repair_roll_spans(seq)
    assert out[3] == ROLL
    assert out[5] == END


def test_orphan_end_to_rest():
    seq = [REST, END, DON]
    out = repair_roll_spans(seq)
    assert out[1] == REST


def test_lone_start_to_rest():
    seq = [REST, ROLL, REST]
    out = repair_roll_spans(seq)
    assert out[1] == REST or out[2] == END


def test_open_roll_gets_end():
    seq = [ROLL, ROLL, ROLL]
    out = repair_roll_spans(seq)
    assert out[-1] == END
    assert all(x in (ROLL, END) for x in out)


if __name__ == "__main__":
    test_hit_inside_roll_becomes_sustain()
    test_orphan_end_to_rest()
    test_lone_start_to_rest()
    test_open_roll_gets_end()
    print("ok")
