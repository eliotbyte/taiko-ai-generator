"""v0.7 frame-sync codec: one REST/DON/KA token per grid slot (position == audio slot)."""

from __future__ import annotations

import numpy as np

from .constants import N_V01_CLASSES

V07_TOK_REST = 0
V07_TOK_DON = 1
V07_TOK_KA = 2
V07_VOCAB_SIZE = N_V01_CLASSES  # 3


def build_shifted_ar_inputs(
    slot_labels: np.ndarray,
    *,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Causal AR over slots:
      token_in[i]  = label[i-1] (REST at i=0)
      token_out[i] = label[i]
      loss_mask[i] = 1 for valid slots
    """
    n = min(int(slot_labels.shape[0]), max_len)
    token_in = np.zeros(max_len, dtype=np.int64)
    token_out = np.zeros(max_len, dtype=np.int64)
    loss_mask = np.zeros(max_len, dtype=np.float32)

    if n > 0:
        token_in[0] = V07_TOK_REST
        if n > 1:
            token_in[1:n] = slot_labels[: n - 1]
        token_out[:n] = slot_labels[:n]
        loss_mask[:n] = 1.0

    return token_in, token_out, loss_mask
