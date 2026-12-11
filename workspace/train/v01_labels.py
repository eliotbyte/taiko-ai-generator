"""v0.1 three-class labels: REST | DON | KA (rolls/sustain → REST)."""

from __future__ import annotations

import numpy as np
import torch

from .constants import NOTE_TO_IDX, N_NOTE_CLASSES, N_V01_CLASSES, V01_NOTE_CLASSES

V01_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(V01_NOTE_CLASSES)}

FULL_TO_V01 = np.zeros(N_NOTE_CLASSES, dtype=np.int64)
for name in ("DON", "DON_BIG", "DON_2P"):
    FULL_TO_V01[NOTE_TO_IDX[name]] = V01_TO_IDX["DON"]
for name in ("KA", "KA_BIG", "KA_2P"):
    FULL_TO_V01[NOTE_TO_IDX[name]] = V01_TO_IDX["KA"]
# REST, rolls, balloons, HIDDEN stay 0

V01_TO_FULL = np.array(
    [NOTE_TO_IDX["REST"], NOTE_TO_IDX["DON"], NOTE_TO_IDX["KA"]],
    dtype=np.int64,
)


def remap_label_indices(labels: np.ndarray) -> np.ndarray:
    return FULL_TO_V01[labels.astype(np.int64, copy=False)]


def remap_label_tensor(labels: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(FULL_TO_V01[labels.cpu().numpy()])


def v01_class_weights(counts: np.ndarray) -> torch.Tensor:
    """Mild inverse-freq; mean=1, no REST floor hack."""
    counts = counts.astype(np.float64)
    inv = 1.0 / (counts + 1e-3)
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32)


def accumulate_v01_counts(path, counts: np.ndarray) -> None:
    with np.load(path, mmap_mode="r", allow_pickle=False) as z:
        flat = FULL_TO_V01[z["note_labels"].reshape(-1)]
        for c in range(N_V01_CLASSES):
            counts[c] += float((flat == c).sum())
