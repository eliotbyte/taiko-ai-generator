"""Inference API for OFFSET prediction (heuristics only, no ML)."""

from __future__ import annotations

from pathlib import Path

from preprocess.audio_feats import load_mono, onset_envelope
from preprocess.offset_baselines import (
    beat_this_downbeat_offset,
    first_onset_baseline,
    heuristic_offset,
    phase_search_offset,
)


def predict_offset(
    audio_path: str | Path,
    *,
    method: str = "heuristic",
    device: str = "cpu",
) -> float:
    """
    Estimate OFFSET (seconds) for an unknown track.

    Methods:
      heuristic       - first_onset (default, best on val)
      first_onset     - first strong onset
      beat_this_downbeat - -t of first Beat This! downbeat
      phase_search    - grid search around first_onset (librosa BPM)
    """
    y, sr = load_mono(Path(audio_path))
    oenv, oenv_times = onset_envelope(y, sr)

    if method == "heuristic":
        return heuristic_offset(y, sr, oenv, oenv_times, device=device)
    if method == "first_onset":
        return first_onset_baseline(oenv, oenv_times)
    if method == "beat_this_downbeat":
        return beat_this_downbeat_offset(y, sr, device=device)
    if method == "phase_search":
        return phase_search_offset(y, sr, oenv, oenv_times)[0]

    raise ValueError(f"unknown offset method: {method}")
