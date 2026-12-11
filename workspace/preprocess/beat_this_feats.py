"""Beat This! wrapper for offset / tempo preprocessing."""

from __future__ import annotations

import numpy as np

_audio2beats = None


def get_audio2beats(device: str | None = None):
    global _audio2beats
    if _audio2beats is None:
        import torch
        from beat_this.inference import Audio2Beats

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _audio2beats = Audio2Beats(checkpoint_path="final0", device=dev, dbn=False)
    return _audio2beats


def detect_beats_beat_this(
    y: np.ndarray, sr: int, *, device: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (beats, downbeats) in seconds."""
    beats, downbeats = get_audio2beats(device)(y.astype(np.float32), sr)
    return (
        np.asarray(beats, dtype=np.float64),
        np.asarray(downbeats, dtype=np.float64),
    )


def estimate_bpm_from_beats(beats: np.ndarray) -> float:
    if len(beats) < 2:
        return 120.0
    ioi = np.diff(beats)
    ioi = ioi[(ioi > 0.2) & (ioi < 2.0)]
    if len(ioi) == 0:
        return 120.0
    bpm = 60.0 / float(np.median(ioi))
    while bpm < 60:
        bpm *= 2
    while bpm > 220:
        bpm /= 2
    return bpm
