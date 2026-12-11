"""Unit tests for v10 chart_metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import NOTE_TO_IDX  # noqa: E402
from train.v10.chart_metrics import (  # noqa: E402
    chart_score,
    composition_gate,
    presence_f1,
    roll_integrity,
    type_macro_f1,
)

REST = NOTE_TO_IDX["REST"]
DON = NOTE_TO_IDX["DON"]
KA = NOTE_TO_IDX["KA"]
DON_BIG = NOTE_TO_IDX["DON_BIG"]
ROLL_START = NOTE_TO_IDX["ROLL_START"]
ROLL_END = NOTE_TO_IDX["ROLL_END"]
BALLOON = NOTE_TO_IDX["BALLOON_START"]


def test_gt_equals_gt_chart_score_near_one():
    seq = np.array(
        [REST, DON, KA, REST, DON_BIG, REST, ROLL_START, REST, REST, ROLL_END, BALLOON],
        dtype=np.int64,
    )
    times = [i * 0.1 for i in range(len(seq))]
    m = chart_score(times, seq, seq)
    assert m["composition_gate"] == 1.0
    assert m["presence_f1"] == 1.0
    assert m["type_macro_f1"] == 1.0
    assert m["roll_integrity"] == 1.0
    assert m["onset_f1"] == 1.0
    assert m["chart_score"] >= 0.99


def test_orphan_end_lowers_roll_integrity():
    good = [REST, ROLL_START, ROLL_START, ROLL_END, REST]
    bad = [REST, ROLL_END, REST, REST, REST]
    assert roll_integrity(good) == 1.0
    assert roll_integrity(bad) == 0.0


def test_unmatched_start_lowers_roll_integrity():
    seq = [REST, ROLL_START, ROLL_START, REST, DON]
    assert roll_integrity(seq) == 0.0


def test_empty_rolls_integrity_one():
    seq = [REST, DON, KA, REST]
    assert roll_integrity(seq) == 1.0


def test_repeated_start_sustain_is_one_span():
    seq = [REST, ROLL_START, ROLL_START, ROLL_START, ROLL_END, REST]
    assert roll_integrity(seq) == 1.0


def test_rest_only_pred_gate_zero():
    gt = np.array([REST, DON, KA, REST], dtype=np.int64)
    pred = np.array([REST, REST, REST, REST], dtype=np.int64)
    times = [0.0, 0.1, 0.2, 0.3]
    gate, info = composition_gate(pred, gt, times=times)
    assert gate == 0.0
    assert info["pred_n_notes"] == 0


def test_sustained_spam_gate_zero():
    # Pred almost all rolls → sustained_pct >= 50
    n = 20
    gt = np.array([REST, DON] * (n // 2), dtype=np.int64)
    pred = np.array(
        [ROLL_START if i % 3 == 0 else ROLL_END if i % 3 == 1 else REST for i in range(n)],
        dtype=np.int64,
    )
    # force high sustained: alternate roll start/end as "notes"
    pred = np.array([ROLL_START, ROLL_END] * (n // 2), dtype=np.int64)
    times = [i * 0.1 for i in range(n)]
    gate, info = composition_gate(pred, gt, times=times)
    assert gate == 0.0
    assert not info["generation_ok"]


def test_roll_score_penalizes_missing_rolls():
    gt = [REST, ROLL_START, ROLL_START, ROLL_END, DON]
    pred = [REST, DON, DON, DON, DON]  # no rolls
    from train.v10.chart_metrics import roll_score

    assert roll_score(pred, gt) == 0.0
    assert roll_score(gt, gt) == 1.0


def test_presence_and_type_partial():
    gt = np.array([REST, DON, KA, DON_BIG], dtype=np.int64)
    pred = np.array([REST, DON, DON, DON], dtype=np.int64)  # wrong types but hits present
    p = presence_f1(pred, gt)
    t = type_macro_f1(pred, gt)
    assert p > 0.5
    assert t < 1.0


if __name__ == "__main__":
    test_gt_equals_gt_chart_score_near_one()
    test_orphan_end_lowers_roll_integrity()
    test_unmatched_start_lowers_roll_integrity()
    test_empty_rolls_integrity_one()
    test_repeated_start_sustain_is_one_span()
    test_rest_only_pred_gate_zero()
    test_sustained_spam_gate_zero()
    test_roll_score_penalizes_missing_rolls()
    test_presence_and_type_partial()
    print("ok")
