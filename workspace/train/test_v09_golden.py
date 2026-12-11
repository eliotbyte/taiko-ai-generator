"""Unit tests for v0.9 golden decode metrics (no GPU / no cache required)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_WS = Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.grid import GridSlot  # noqa: E402
from train.metrics import ChartEvent, onset_f1  # noqa: E402
from train.v01_labels import V01_TO_FULL  # noqa: E402
from train.v09_golden import (  # noqa: E402
    _alternation_from_slots,
    _density,
    _slot_tol_ms,
    v01_labels_to_slots,
)
from train.v09_tokens import (  # noqa: E402
    V09_TOK_DON,
    V09_TOK_EOS,
    V09_TOK_GAP_BASE,
    V09_TOK_KA,
    event_tokens_to_labels,
    labels_to_event_tokens,
)


def _slots_from_v01(labels: np.ndarray, dt: float = 0.125) -> list[GridSlot]:
    times = np.arange(len(labels), dtype=np.float32) * dt
    return v01_labels_to_slots(labels, times)


def test_slot_tol_is_one_grid_period():
    times = np.arange(8, dtype=np.float64) * 0.125
    assert abs(_slot_tol_ms(times) - 125.0) < 1e-6


def test_v01_labels_to_slots_maps_don_ka():
    labels = np.array([0, 1, 0, 2], dtype=np.int64)
    slots = _slots_from_v01(labels)
    assert [s.note_idx for s in slots] == [
        int(V01_TO_FULL[0]),
        int(V01_TO_FULL[1]),
        int(V01_TO_FULL[0]),
        int(V01_TO_FULL[2]),
    ]


def test_event_decode_then_onset_f1_perfect_match():
    labels = np.zeros(16, dtype=np.int64)
    labels[0] = 1
    labels[4] = 2
    labels[8] = 1
    tokens = labels_to_event_tokens(labels)
    pred = event_tokens_to_labels(tokens, len(labels))
    times = np.arange(len(labels), dtype=np.float32) * 0.125
    slots = v01_labels_to_slots(pred, times)
    pred_events = [
        ChartEvent(time=s.chart_time, type="DON" if s.note_idx == int(V01_TO_FULL[1]) else "KA")
        for s in slots
        if s.note_idx in (int(V01_TO_FULL[1]), int(V01_TO_FULL[2]))
    ]
    gt_events = list(pred_events)
    m = onset_f1(pred_events, gt_events, tol_ms=_slot_tol_ms(times), type_aware=True)
    assert m["f1"] == 1.0
    assert _density(len(pred_events), len(labels)) == 3 / 16


def test_metronome_has_zero_alternation_and_high_top_bar():
    labels = np.zeros(64, dtype=np.int64)
    labels[::4] = 1  # DON every beat
    slots = _slots_from_v01(labels)
    assert _alternation_from_slots(slots) == 0.0
    from train.golden_pattern import slot_pattern_metrics

    pat = slot_pattern_metrics(slots)
    assert pat["ka_ratio"] == 0.0
    assert pat["top_bar_pct"] >= 0.99


def test_don_ka_alternate_has_high_alternation():
    labels = np.zeros(16, dtype=np.int64)
    labels[0::2] = 1
    labels[1::2] = 2
    assert _alternation_from_slots(_slots_from_v01(labels)) == 1.0


def test_gap_tokens_place_hits_on_expected_slots():
    # GAP_3 then DON → hit at slot 3; GAP_0 then KA → hit at slot 4
    tokens = np.array(
        [0, V09_TOK_GAP_BASE + 3, V09_TOK_DON, V09_TOK_GAP_BASE + 0, V09_TOK_KA, V09_TOK_EOS],
        dtype=np.int64,
    )
    labels = event_tokens_to_labels(tokens, 8)
    assert labels[3] == 1
    assert labels[4] == 2
    assert labels.sum() == 3  # 1+2
