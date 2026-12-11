"""Note-class weights for cross-entropy (M5+)."""

from __future__ import annotations

import numpy as np
import torch

from .constants import N_NOTE_CLASSES, NOTE_TO_IDX

SUSTAIN_IDX = (
    NOTE_TO_IDX["ROLL_START"],
    NOTE_TO_IDX["ROLL_BIG_START"],
    NOTE_TO_IDX["BALLOON_START"],
    NOTE_TO_IDX["BALLOON_BIG_START"],
    NOTE_TO_IDX["ROLL_END"],
)


def compute_note_class_weights(
    counts: np.ndarray,
    *,
    sustain_scale: float = 0.25,
    rest_floor_ratio: float = 2.0,
) -> torch.Tensor:
    """Inverse-freq with sustain downweight and REST loss floor (anti spam)."""
    present = counts > 0
    inv = np.ones(N_NOTE_CLASSES, dtype=np.float64)
    inv[present] = 1.0 / (counts[present] + 1e-3)
    for i in SUSTAIN_IDX:
        if present[i]:
            inv[i] *= sustain_scale
    active = inv[present]
    if active.size:
        floor = float(active.max() * rest_floor_ratio)
        inv[NOTE_TO_IDX["REST"]] = max(inv[NOTE_TO_IDX["REST"]], floor)
        inv[present] = inv[present] / inv[present].mean()
    return torch.tensor(inv, dtype=torch.float32)
