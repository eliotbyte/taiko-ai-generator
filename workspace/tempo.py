"""Constant-tempo grid estimate from audio: BPM, beat phase and downbeat.

Kept deliberately simple (numpy only) so the same algorithm runs in the browser (web/tempo.js).

  onset   spectral flux of the log-mel (slotnet.data.onset_curve), ~100 frames/s
  coarse  comb score over BPM 60..300 (step 0.5): best phase per BPM, mean onset at beats
          + 0.5 × at half beats (8ths); folded into [BPM_LO, BPM_HI)
  octave  below OCTAVE_AMBIG BPM, if half-beat onsets are ≥ OCTAVE_RATIO of on-beat onsets the
          tempo is doubled (fit on 600 TJA songs, 88% exact BPM on 300 held-out vs 76% without)
  fine    ±0.6 BPM in 0.01 steps, phase in 0.25-frame steps — needed because a 0.1% BPM error
          drifts a third of a beat over two minutes
  bar     downbeat = which of the 4 beat phases has the most onset in the lowest 8 mel bands
          (kick); ~45% right vs 25% chance — weak, the UI lets the user shift the bar
"""

from __future__ import annotations

import numpy as np

BPM_LO, BPM_HI = 90.0, 250.0  # taiko charts: GT BPM p05..p95 ≈ 95..230
OCTAVE_AMBIG, OCTAVE_RATIO = 120.0, 0.6


def _interp(o: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return np.interp(pos, np.arange(len(o)), o)


def comb_score(o: np.ndarray, period: float, phases: np.ndarray, half_weight: float = 0.5) -> np.ndarray:
    """Mean onset at beats (and half beats) for each phase. period/phases in frames."""
    n_beats = int((len(o) - 1 - phases.max()) // period)
    if n_beats < 8:
        return np.full(len(phases), -np.inf)
    k = np.arange(n_beats) * period
    pos = phases[:, None] + k[None, :]
    s = _interp(o, pos).mean(axis=1)
    if half_weight:
        s = s + half_weight * _interp(o, pos + period / 2).mean(axis=1)
    return s


def _best(o: np.ndarray, fps: float, bpms: np.ndarray, phase_step: float) -> tuple[float, float, float]:
    best = (-np.inf, 0.0, 0.0)
    for bpm in bpms:
        period = 60.0 * fps / bpm
        phases = np.arange(0.0, period, phase_step)
        s = comb_score(o, period, phases)
        i = int(np.argmax(s))
        if s[i] > best[0]:
            best = (float(s[i]), float(bpm), float(phases[i]))
    return best


def fold_octave(bpm: float) -> float:
    while bpm < BPM_LO:
        bpm *= 2
    while bpm >= BPM_HI:
        bpm /= 2
    return bpm


def estimate(onset: np.ndarray, fps: float, low_onset: np.ndarray | None = None) -> dict:
    """Return {"bpm", "beat0" (s, first beat >= 0), "downbeat0" (s), "score"}."""
    o = np.clip(onset, 0, None)
    # coarse on the folded range, both octaves scored and compared at equal footing
    _, bpm_c, _ = _best(o, fps, np.arange(BPM_LO, BPM_HI, 0.5), 1.0)
    bpm_c = fold_octave(bpm_c)
    score, bpm, phase = _best(o, fps, np.arange(bpm_c - 0.6, bpm_c + 0.6, 0.01), 0.25)
    if bpm < OCTAVE_AMBIG and 2 * bpm < BPM_HI:
        p = 60.0 * fps / bpm
        on = comb_score(o, p, np.array([phase]), 0)[0]
        half = comb_score(o, p, np.array([phase + p / 2]), 0)[0]
        if half >= OCTAVE_RATIO * max(on, 1e-6):
            bpm *= 2
    period = 60.0 * fps / bpm
    beat0 = phase / fps
    # downbeat: beat index mod 4 with the strongest (low-band) onsets
    src = np.clip(low_onset, 0, None) if low_onset is not None else o
    n_beats = int((len(src) - 1 - phase) // period)
    beat_pos = phase + np.arange(n_beats) * period
    vals = _interp(src, beat_pos)
    bar = [vals[j::4].mean() for j in range(4)]
    j = int(np.argmax(bar))
    return {"bpm": bpm, "beat0": beat0, "downbeat0": beat0 + j * period / fps, "score": score}


def low_band_onset(mel: np.ndarray, n_low: int = 8) -> np.ndarray:
    """Flux of the lowest mel bands (kick drum) — downbeat cue."""
    low = mel[:, :n_low]
    flux = np.maximum(np.diff(low, axis=0, prepend=low[:1]), 0.0).sum(axis=1)
    return (flux - flux.mean()) / (flux.std() + 1e-6)
