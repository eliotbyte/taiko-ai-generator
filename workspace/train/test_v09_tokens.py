"""Contract tests for v0.9 Normal-only event tokens."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_WS = Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.v09_tokens import (  # noqa: E402
    V09_TOK_DON,
    V09_TOK_KA,
    event_tokens_to_labels,
    labels_to_event_tokens,
)


def test_event_codec_roundtrips_rest_don_ka_with_long_gap():
    labels = np.zeros(140, dtype=np.int64)
    labels[0] = 1
    labels[67] = 2
    labels[139] = 1

    tokens = labels_to_event_tokens(labels)

    assert V09_TOK_DON in tokens
    assert V09_TOK_KA in tokens
    assert np.array_equal(event_tokens_to_labels(tokens, len(labels)), labels)


def test_event_codec_ignores_non_normal_note_classes():
    labels = np.array([0, 1, 3, 2, 8, 0], dtype=np.int64)

    tokens = labels_to_event_tokens(labels)

    assert np.array_equal(
        event_tokens_to_labels(tokens, len(labels)),
        np.array([0, 1, 0, 2, 0, 0], dtype=np.int64),
    )
