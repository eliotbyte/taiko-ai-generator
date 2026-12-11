"""Runtime genre + section context (M4 inference)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from preprocess.musicnn_tagger import framewise_tagging, top32_vector_in_window
from preprocess.section_energy import (
    SECTION_TO_ID,
    label_sections,
    load_mono_full,
    rms_envelope,
)
from train.constants import BEATS_PER_CHUNK, STYLE_DIM


def style_vec_for_window(
    frame_scores: np.ndarray,
    frame_times: np.ndarray,
    t_start: float,
    t_end: float,
) -> np.ndarray:
    vec = np.zeros(STYLE_DIM, dtype=np.float32)
    tags = top32_vector_in_window(frame_scores, frame_times, t_start, t_end)
    for i, row in enumerate(tags[:STYLE_DIM]):
        vec[i] = float(row["score"])
    return vec


def section_id_for_chunk(
    chunks_meta: list[dict],
    chunk_idx: int,
) -> int:
    for ch in chunks_meta:
        if ch["chunk_idx"] == chunk_idx:
            return int(SECTION_TO_ID.get(ch.get("section", "other"), 6))
    return int(SECTION_TO_ID.get("other", 6))


def build_section_index(
    y: np.ndarray,
    sr: int,
    *,
    duration_sec: float,
    offset_sec: float,
    bpm: float,
) -> list[dict]:
    """Energy-heuristic sections aligned to 8-beat chart chunks."""
    from preprocess.chart_chunks import beat_chunks

    pad = max(0.0, -offset_sec)
    chunks = beat_chunks(duration_sec, offset_sec, bpm)
    for ch in chunks:
        ch["t_start"] = ch["t_start"] + pad
        ch["t_end"] = ch["t_end"] + pad

    rms, times = rms_envelope(y, sr)
    from preprocess.section_energy import attach_chunk_energy

    attach_chunk_energy(chunks, rms, times)
    label_sections(chunks)
    return chunks


def compute_audio_context(
    audio_path: Path,
    offset_sec: float,
    bpm: float,
    *,
    use_genre: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, list[dict]]:
    """
    Returns (genre_frame_scores, genre_frame_times, section_chunks_meta).
    genre arrays are None when use_genre=False.
    """
    y, sr = load_mono_full(audio_path)
    duration = len(y) / sr - max(0.0, -offset_sec)

    section_meta = build_section_index(
        y, sr, duration_sec=duration, offset_sec=offset_sec, bpm=bpm
    )

    if not use_genre:
        return None, None, section_meta

    try:
        scores, times = framewise_tagging(audio_path)
        return scores, times, section_meta
    except Exception:
        return None, None, section_meta
