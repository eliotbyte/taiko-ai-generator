"""Shared 8-beat chart chunk grid (GT offset + constant BPM)."""

from __future__ import annotations

BEATS_PER_CHUNK = 8


def beat_chunks(
    duration_sec: float,
    offset: float,
    bpm: float,
    *,
    beats_per_chunk: int = BEATS_PER_CHUNK,
) -> list[dict]:
    if bpm <= 0:
        return []
    beat_dur = 60.0 / bpm
    chunk_dur = beats_per_chunk * beat_dur
    t0 = -offset
    chunks: list[dict] = []
    i = 0
    while True:
        start = t0 + i * chunk_dur
        end = start + chunk_dur
        if start >= duration_sec - 0.05:
            break
        end = min(end, duration_sec)
        if end - start < 0.2:
            break
        mid = (start + end) / 2.0
        chunks.append(
            {
                "chunk_idx": i,
                "chart_beat_start": i * beats_per_chunk,
                "chart_beat_end": (i + 1) * beats_per_chunk,
                "t_start": round(start, 4),
                "t_end": round(end, 4),
                "position_frac": round(mid / max(duration_sec, 1e-6), 4),
            }
        )
        i += 1
    return chunks
