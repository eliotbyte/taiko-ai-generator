"""v0.4 label space: DON/KA/BIG/ROLL/BALLOON on grid (not collapsed to 3-class)."""

from __future__ import annotations

import numpy as np
import torch

from .constants import N_NOTE_CLASSES, NOTE_TO_IDX

V04_NOTE_CLASSES: tuple[str, ...] = (
    "REST",
    "DON",
    "KA",
    "DON_BIG",
    "KA_BIG",
    "ROLL_START",
    "ROLL_BIG",
    "ROLL_END",
    "BALLOON_START",
)
N_V04_CLASSES = len(V04_NOTE_CLASSES)
V04_TO_IDX: dict[str, int] = {n: i for i, n in enumerate(V04_NOTE_CLASSES)}

FULL_TO_V04 = np.zeros(N_NOTE_CLASSES, dtype=np.int64)
for name in ("DON", "DON_2P"):
    FULL_TO_V04[NOTE_TO_IDX[name]] = V04_TO_IDX["DON"]
for name in ("KA", "KA_2P"):
    FULL_TO_V04[NOTE_TO_IDX[name]] = V04_TO_IDX["KA"]
FULL_TO_V04[NOTE_TO_IDX["DON_BIG"]] = V04_TO_IDX["DON_BIG"]
FULL_TO_V04[NOTE_TO_IDX["KA_BIG"]] = V04_TO_IDX["KA_BIG"]
FULL_TO_V04[NOTE_TO_IDX["ROLL_START"]] = V04_TO_IDX["ROLL_START"]
FULL_TO_V04[NOTE_TO_IDX["ROLL_BIG_START"]] = V04_TO_IDX["ROLL_BIG"]
FULL_TO_V04[NOTE_TO_IDX["ROLL_END"]] = V04_TO_IDX["ROLL_END"]
FULL_TO_V04[NOTE_TO_IDX["BALLOON_START"]] = V04_TO_IDX["BALLOON_START"]
# BALLOON_BIG_START → BALLOON_START for stub
FULL_TO_V04[NOTE_TO_IDX["BALLOON_BIG_START"]] = V04_TO_IDX["BALLOON_START"]

V04_TO_FULL = np.array(
    [
        NOTE_TO_IDX["REST"],
        NOTE_TO_IDX["DON"],
        NOTE_TO_IDX["KA"],
        NOTE_TO_IDX["DON_BIG"],
        NOTE_TO_IDX["KA_BIG"],
        NOTE_TO_IDX["ROLL_START"],
        NOTE_TO_IDX["ROLL_BIG_START"],
        NOTE_TO_IDX["ROLL_END"],
        NOTE_TO_IDX["BALLOON_START"],
    ],
    dtype=np.int64,
)


def remap_to_v04(labels: np.ndarray) -> np.ndarray:
    return FULL_TO_V04[labels.astype(np.int64, copy=False)]


V04_SUSTAIN_IDX = (
    V04_TO_IDX["ROLL_START"],
    V04_TO_IDX["ROLL_BIG"],
    V04_TO_IDX["ROLL_END"],
    V04_TO_IDX["BALLOON_START"],
)


def v04_class_weights(counts: np.ndarray) -> torch.Tensor:
    """Plain inverse-freq (legacy). Prefer compute_v04_note_weights for train."""
    counts = counts.astype(np.float64)
    inv = 1.0 / (counts + 1e-3)
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32)


def compute_v04_note_weights(
    counts: np.ndarray,
    *,
    sustain_scale: float = 0.25,
    rest_floor_ratio: float = 0.35,
    ka_boost: float = 1.5,
    don_boost: float = 1.5,
) -> torch.Tensor:
    """V04 CE weights balanced against spam AND always-REST collapse.

    Recipe:
    1) inverse-freq
    2) damp sustain (anti roll/balloon spam)
    3) mild boost DON/KA (main hits)
    4) cap rare tails (KA_BIG etc.) so they don't dominate the mean
    5) REST floored only vs DON*rest_floor_ratio (default 0.35) — enough
       that REST isn't free, not enough to force always-REST
    """
    counts = counts.astype(np.float64)
    present = counts > 0
    inv = np.ones(N_V04_CLASSES, dtype=np.float64)
    inv[present] = 1.0 / (counts[present] + 1e-3)
    for i in V04_SUSTAIN_IDX:
        if present[i]:
            inv[i] *= sustain_scale
    don_i = V04_TO_IDX["DON"]
    ka_i = V04_TO_IDX["KA"]
    rest_i = V04_TO_IDX["REST"]
    if present[don_i]:
        inv[don_i] *= don_boost
    if present[ka_i]:
        inv[ka_i] *= ka_boost
    ka_big_i = V04_TO_IDX["KA_BIG"]
    if present[ka_big_i] and ka_boost > 1.0:
        inv[ka_big_i] *= min(ka_boost, 2.5)
    hit_mask = present.copy()
    hit_mask[rest_i] = False
    if hit_mask.any():
        hit_mean = float(inv[hit_mask].mean())
        inv[hit_mask] = np.minimum(inv[hit_mask], hit_mean * 4.0)
        # REST: between 0.2× and 0.6× DON (or hit_mean if DON missing)
        ref = float(inv[don_i]) if present[don_i] else hit_mean
        lo = ref * max(0.15, rest_floor_ratio * 0.5)
        hi = ref * max(rest_floor_ratio, 0.6)
        inv[rest_i] = float(np.clip(inv[rest_i], lo, hi))
    inv[present] = inv[present] / inv[present].mean()
    return torch.tensor(inv, dtype=torch.float32)
