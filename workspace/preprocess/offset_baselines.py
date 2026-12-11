"""Offset estimation baselines and scoring."""

from __future__ import annotations

import numpy as np

from preprocess.audio_feats import detect_beats_librosa, onset_envelope, sample_oenv
from preprocess.beat_this_feats import detect_beats_beat_this, estimate_bpm_from_beats


def median_baseline(median_offset: float) -> float:
    return median_offset


def first_onset_baseline(
    oenv: np.ndarray,
    oenv_times: np.ndarray,
    *,
    threshold_frac: float = 0.35,
) -> float:
    """Map first strong onset to approximate offset (weak heuristic)."""
    peak = float(np.max(oenv)) if len(oenv) else 0.0
    if peak <= 0:
        return -2.0
    thr = peak * threshold_frac
    idx = np.argmax(oenv >= thr)
    if oenv[idx] < thr:
        return -2.0
    t_onset = float(oenv_times[idx])
    return -t_onset


def _estimate_bpm_from_beats(beats: np.ndarray) -> float:
    return estimate_bpm_from_beats(beats)


def phase_search_offset(
    y: np.ndarray,
    sr: int,
    oenv: np.ndarray,
    oenv_times: np.ndarray,
    *,
    offset_min: float = -20.0,
    offset_max: float = -0.01,
    step: float = 0.05,
    bpm: float | None = None,
    window_sec: float = 12.0,
    search_center: float | None = None,
    search_radius: float = 8.0,
) -> tuple[float, float]:
    """Find offset maximizing onset energy on a quarter-note grid."""
    duration = len(y) / sr
    beats = detect_beats_librosa(y, sr)
    if bpm is None:
        bpm = _estimate_bpm_from_beats(beats)

    if search_center is None:
        search_center = first_onset_baseline(oenv, oenv_times)

    lo = max(offset_min, search_center - search_radius)
    hi = min(offset_max, search_center + search_radius * 0.5)
    if lo >= hi:
        lo, hi = offset_min, offset_max

    period = 60.0 / bpm
    quarter = period / 4.0

    best_off = float(search_center)
    best_score = -1.0

    for off in np.arange(lo, hi + 1e-9, step):
        grid_anchor = -off
        if grid_anchor < -0.25 or grid_anchor > duration:
            continue
        score = 0.0
        n = 0
        t_end = min(grid_anchor + window_sec, duration)
        t = grid_anchor
        while t < t_end:
            if t >= 0:
                score += sample_oenv(oenv, oenv_times, t)
                n += 1
            t += quarter
        if n == 0:
            continue
        score /= n
        if score > best_score:
            best_score = score
            best_off = float(off)

    return best_off, best_score


def beat_align_offset(
    y: np.ndarray,
    sr: int,
    oenv: np.ndarray,
    oenv_times: np.ndarray,
    *,
    offset_min: float = -20.0,
    offset_max: float = -0.01,
    step: float = 0.05,
    window_sec: float = 12.0,
    search_radius: float = 8.0,
) -> float:
    """Align beat phase to grid anchor; score beats within window after anchor."""
    beats = detect_beats_librosa(y, sr)
    if len(beats) < 4:
        return phase_search_offset(y, sr, oenv, oenv_times, window_sec=window_sec)[0]

    bpm = _estimate_bpm_from_beats(beats)
    period = 60.0 / bpm
    center = first_onset_baseline(oenv, oenv_times)
    lo = max(offset_min, center - search_radius)
    hi = min(offset_max, center + search_radius * 0.5)
    if lo >= hi:
        lo, hi = offset_min, offset_max

    best_off = float(center)
    best_score = -1e9

    for off in np.arange(lo, hi + 1e-9, step):
        anchor = -off
        if anchor < -0.5:
            continue
        window_beats = beats[(beats >= anchor) & (beats < anchor + window_sec)]
        if len(window_beats) < 3:
            continue
        phases = (window_beats - anchor) % period
        phase_err = np.minimum(phases, period - phases)
        beat_score = float(np.mean(np.exp(-phase_err / 0.04)))
        onset_score = float(
            np.mean([sample_oenv(oenv, oenv_times, b) for b in window_beats[:16]])
        )
        score = beat_score * 0.6 + onset_score * 0.4
        if score > best_score:
            best_score = score
            best_off = float(off)

    return best_off


def beat_this_downbeat_offset(
    y: np.ndarray,
    sr: int,
    *,
    device: str | None = None,
    index: int = 0,
) -> float:
    """OFFSET = negative time of Beat This! downbeat."""
    _, downbeats = detect_beats_beat_this(y, sr, device=device)
    if len(downbeats) <= index:
        return -2.0
    return -float(downbeats[index])


def beat_this_phase_search_offset(
    y: np.ndarray,
    sr: int,
    oenv: np.ndarray,
    oenv_times: np.ndarray,
    *,
    device: str | None = None,
) -> float:
    """Phase search with Beat This! BPM, centered on first downbeat."""
    beats, downbeats = detect_beats_beat_this(y, sr, device=device)
    center = -float(downbeats[0]) if len(downbeats) else first_onset_baseline(oenv, oenv_times)
    bpm = estimate_bpm_from_beats(beats)
    return phase_search_offset(
        y, sr, oenv, oenv_times, bpm=bpm, search_center=center, search_radius=6.0
    )[0]


def heuristic_offset(
    y: np.ndarray,
    sr: int,
    oenv: np.ndarray,
    oenv_times: np.ndarray,
    *,
    device: str | None = None,
) -> float:
    """Default: first strong onset (best median on val; CNN training did not help)."""
    _ = device
    return first_onset_baseline(oenv, oenv_times)
