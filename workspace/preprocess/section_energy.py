"""Energy-based section labels per 8-beat chart chunk (M2 fallback)."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from preprocess.audio_feats import N_FFT, HOP, TARGET_SR

SECTION_LABELS = ("intro", "verse", "chorus", "bridge", "climax", "outro", "other")
SECTION_TO_ID = {name: idx for idx, name in enumerate(SECTION_LABELS)}


def load_mono_full(path: Path) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    return y, sr


def rms_envelope(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=HOP)
    return rms.astype(np.float32), times.astype(np.float32)


def mean_rms_in_window(
    rms: np.ndarray, times: np.ndarray, t_start: float, t_end: float
) -> float:
    if t_end <= t_start:
        return 0.0
    mask = (times >= t_start) & (times < t_end)
    if not np.any(mask):
        idx = int(np.argmin(np.abs(times - (t_start + t_end) / 2.0)))
        return float(rms[idx])
    return float(rms[mask].mean())


def attach_chunk_energy(
    chunks: list[dict], rms: np.ndarray, times: np.ndarray
) -> None:
    for ch in chunks:
        ch["mean_energy"] = round(
            mean_rms_in_window(rms, times, ch["t_start"], ch["t_end"]), 6
        )


def label_sections(chunks: list[dict]) -> None:
    if not chunks:
        return

    energies = [ch["mean_energy"] for ch in chunks]
    emin, emax = min(energies), max(energies)
    span = emax - emin or 1.0
    for ch in chunks:
        ch["energy_norm"] = round((ch["mean_energy"] - emin) / span, 4)

    middle = [ch for ch in chunks if 0.12 <= ch["position_frac"] <= 0.88]
    climax_idx = (
        max(middle, key=lambda ch: ch["mean_energy"])["chunk_idx"] if middle else None
    )

    for ch in chunks:
        pos = ch["position_frac"]
        en = ch["energy_norm"]
        if pos < 0.12:
            section = "intro"
        elif pos > 0.88:
            section = "outro"
        elif climax_idx is not None and ch["chunk_idx"] == climax_idx:
            section = "climax"
        elif en >= 0.65:
            section = "chorus"
        elif en <= 0.35:
            section = "verse"
        elif 0.30 < pos < 0.70:
            section = "bridge"
        else:
            section = "other"
        ch["section"] = section
        ch["section_id"] = SECTION_TO_ID[section]


def section_chunks_for_audio(
    path: Path,
    *,
    duration_sec: float,
    offset: float,
    bpm: float,
    beats_per_chunk: int,
) -> list[dict]:
    from preprocess.chart_chunks import beat_chunks

    y, sr = load_mono_full(path)
    duration = float(duration_sec or len(y) / sr)
    rms, times = rms_envelope(y, sr)

    chunks = beat_chunks(
        duration_sec=duration,
        offset=offset,
        bpm=bpm,
        beats_per_chunk=beats_per_chunk,
    )
    attach_chunk_energy(chunks, rms, times)
    label_sections(chunks)
    return chunks
