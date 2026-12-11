"""Unit tests for chart boredom metric."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_WS = Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.chart_boredom import (  # noqa: E402
    default_normalization_anchors,
    normalize_boredom,
    slot_boredom_features,
    synthetic_anchor_labels,
)
from train.v01_labels import V01_TO_IDX  # noqa: E402

_DON = V01_TO_IDX["DON"]
_KA = V01_TO_IDX["KA"]


def _norm_anchors():
    a = default_normalization_anchors()
    return a["low_raw"], a["high_raw"]


def test_don_every_slot_is_max_boredom():
    labels = synthetic_anchor_labels()["don_every_slot"]
    low, high = _norm_anchors()
    feat = slot_boredom_features(labels, norm_low=low, norm_high=high)
    assert feat.boredom_score >= 0.95
    assert feat.m_ka >= 0.99
    assert feat.m_grid >= 0.99
    assert feat.m_ioi >= 0.99


def test_syncopated_mix_is_low_boredom():
    labels = synthetic_anchor_labels()["syncopated_mix"]
    low, high = _norm_anchors()
    feat = slot_boredom_features(labels, norm_low=low, norm_high=high)
    assert feat.boredom_score <= 0.35
    assert feat.syncopation > 0.5


def test_on_beat_only_high_m_beat():
    n = 64
    labels = np.zeros(n, dtype=np.int64)
    labels[0::4] = _DON
    feat = slot_boredom_features(labels)
    assert feat.m_beat >= 0.99
    assert feat.syncopation == 0.0


def test_don_ka_alternate_between_anchors():
    labels = synthetic_anchor_labels()["don_ka_alternate"]
    low, high = _norm_anchors()
    feat = slot_boredom_features(labels, norm_low=low, norm_high=high)
    assert 0.25 < feat.boredom_score < 0.75
    assert feat.alternation >= 0.99


def test_normalize_clamps():
    low, high = _norm_anchors()
    assert normalize_boredom(high, low_raw=low, high_raw=high) >= 0.99
    assert normalize_boredom(low, low_raw=low, high_raw=high) <= 0.01


if __name__ == "__main__":
    test_don_every_slot_is_max_boredom()
    test_syncopated_mix_is_low_boredom()
    test_on_beat_only_high_m_beat()
    test_don_ka_alternate_between_anchors()
    test_normalize_clamps()
    print("all chart boredom tests passed")
