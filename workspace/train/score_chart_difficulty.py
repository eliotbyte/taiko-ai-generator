#!/usr/bin/env python3
"""
Compute per-song difficulty score for a given course (default: Normal).

Uses cached chunk labels (mmap .npz) to avoid reparsing TJA and to match training data.
Focus: DON/KA only (BIG/2P collapsed), rolls/balloons ignored for scoring.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import NOTE_TO_IDX, SLOTS_PER_CHUNK, STAGE_TO_IDX  # noqa: E402
from train.dataset import ChartChunkDataset  # noqa: E402
from train.songs import load_golden_ids, select_m3_songs  # noqa: E402


DON_SET = {
    NOTE_TO_IDX["DON"],
    NOTE_TO_IDX["DON_BIG"],
    NOTE_TO_IDX["DON_2P"],
}
KA_SET = {
    NOTE_TO_IDX["KA"],
    NOTE_TO_IDX["KA_BIG"],
    NOTE_TO_IDX["KA_2P"],
}
NOTE_SET = DON_SET | KA_SET


@dataclass(frozen=True)
class SongFeatures:
    song_id: str
    n_slots: int
    n_notes: int
    bpm_est: float
    notes_per_beat: float
    p95_notes_per_2beats: float
    bpm_pressure: float
    alternation: float
    syncopation: float
    pattern_entropy: float
    raw_score: float = 0.0
    difficulty: float = 0.0


def _safe_median_diff(times: np.ndarray) -> float:
    if times.size < 2:
        return 0.0
    dt = np.diff(times.astype(np.float64, copy=False))
    dt = dt[np.isfinite(dt) & (dt > 1e-6)]
    if dt.size == 0:
        return 0.0
    return float(np.median(dt))


def _entropy_from_counts(counts: dict[tuple[int, int], int]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / tot
        h -= p * math.log(p + 1e-12)
    return float(h)


def _robust_z(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64, copy=False)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad + 1e-9
    return (x - med) / scale


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _song_features_from_cache(song_id: str, z: np.lib.npyio.NpzFile) -> SongFeatures | None:
    # arrays: (n_chunks, 32)
    labels = np.asarray(z["note_labels"], dtype=np.int64)
    times = np.asarray(z["chart_times"], dtype=np.float32)
    if labels.ndim != 2 or labels.shape[1] != SLOTS_PER_CHUNK or times.shape != labels.shape:
        return None

    # Sort rows by chunk_idx to reconstruct song order.
    chunk_idx = np.asarray(z["chunk_idx"], dtype=np.int64)
    order = np.argsort(chunk_idx, kind="stable")
    labels = labels[order].reshape(-1)
    times = times[order].reshape(-1).astype(np.float64)

    n_slots = int(labels.shape[0])
    if n_slots <= 0:
        return None

    is_note = np.isin(labels, list(NOTE_SET))
    n_notes = int(is_note.sum())

    # Estimate BPM from grid slot spacing: 4 slots per beat.
    dt = _safe_median_diff(times)
    bpm_est = 0.0 if dt <= 0 else float(60.0 / (dt * 4.0))
    bpm_est = float(np.clip(bpm_est, 30.0, 400.0)) if bpm_est > 0 else 0.0

    beats = n_slots / 4.0
    notes_per_beat = (n_notes / beats) if beats > 0 else 0.0

    # Local density over 2 beats = 8 slots.
    if n_slots >= 8:
        win = 8
        dense = np.convolve(is_note.astype(np.float32), np.ones(win, dtype=np.float32), mode="valid")
        p95_notes_per_2beats = float(np.percentile(dense, 95))
    else:
        p95_notes_per_2beats = 0.0

    bpm_pressure = notes_per_beat * (bpm_est / 180.0) if bpm_est > 0 else 0.0

    # DON/KA alternation and syncopation
    if n_notes >= 2:
        note_pos = np.nonzero(is_note)[0].astype(np.int64)
        note_lbl = labels[note_pos]
        note_type = np.where(np.isin(note_lbl, list(DON_SET)), 0, 1).astype(np.int8)
        alternation = float((note_type[1:] != note_type[:-1]).mean())
    else:
        alternation = 0.0

    if n_notes > 0:
        note_pos = np.nonzero(is_note)[0].astype(np.int64)
        strong = (note_pos % 4) == 0
        syncopation = float((~strong).mean())
    else:
        syncopation = 0.0

    # Pattern entropy over (gap_slots_capped, type) pairs in note event stream.
    counts: dict[tuple[int, int], int] = {}
    if n_notes >= 2:
        note_pos = np.nonzero(is_note)[0].astype(np.int64)
        note_lbl = labels[note_pos]
        note_type = np.where(np.isin(note_lbl, list(DON_SET)), 0, 1).astype(np.int8)
        gaps = np.diff(note_pos) - 1
        gaps = np.clip(gaps, 0, 31).astype(np.int64)
        for g, t in zip(gaps.tolist(), note_type[1:].tolist()):
            key = (int(g), int(t))
            counts[key] = counts.get(key, 0) + 1
    pattern_entropy = _entropy_from_counts(counts)

    return SongFeatures(
        song_id=song_id,
        n_slots=n_slots,
        n_notes=n_notes,
        bpm_est=bpm_est,
        notes_per_beat=notes_per_beat,
        p95_notes_per_2beats=p95_notes_per_2beats,
        bpm_pressure=bpm_pressure,
        alternation=alternation,
        syncopation=syncopation,
        pattern_entropy=pattern_entropy,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Score per-song chart difficulty (DON/KA only).")
    ap.add_argument("--difficulty", default="Normal")
    ap.add_argument("--storage", choices=("mmap", "ram"), default="mmap")
    ap.add_argument("--out-dir", type=Path, default=_ROOT / "workspace" / "train" / "outputs" / "v05")
    args = ap.parse_args()

    course = str(args.difficulty)
    if course not in STAGE_TO_IDX:
        raise SystemExit(f"unknown course {course!r}; expected one of {list(STAGE_TO_IDX.keys())}")

    t0 = time.time()
    ids = sorted(
        set(select_m3_songs(split="train"))
        | set(select_m3_songs(split="val"))
        | set(load_golden_ids())  # eval-only songs; metadata for golden inference
    )

    # Build Normal-only cache view. This will hit existing v0.1 caches or build them once.
    ds = ChartChunkDataset(ids, stages=(course,), storage=args.storage)  # type: ignore[arg-type]
    if ds.storage != "mmap":
        raise SystemExit("score script expects storage=mmap for speed; pass --storage mmap")

    # Gather per-song cache paths (one per song) from refs.
    by_song_path: dict[str, Path] = {}
    for ref in ds.refs:
        by_song_path[ref.song_id] = ref.cache_path

    feats: list[SongFeatures] = []
    for sid, path in by_song_path.items():
        try:
            with np.load(path, mmap_mode="r", allow_pickle=False) as z:
                sf = _song_features_from_cache(sid, z)
        except OSError:
            sf = None
        if sf is not None:
            feats.append(sf)

    if not feats:
        raise SystemExit("no songs scored (empty feature list)")

    # Robust-z per feature, then weighted sum.
    notes_per_beat = np.array([f.notes_per_beat for f in feats], dtype=np.float64)
    p95_local = np.array([f.p95_notes_per_2beats for f in feats], dtype=np.float64)
    bpm_pressure = np.array([f.bpm_pressure for f in feats], dtype=np.float64)
    alternation = np.array([f.alternation for f in feats], dtype=np.float64)
    syncopation = np.array([f.syncopation for f in feats], dtype=np.float64)
    pat_ent = np.array([f.pattern_entropy for f in feats], dtype=np.float64)

    raw = (
        0.30 * _robust_z(notes_per_beat)
        + 0.20 * _robust_z(p95_local)
        + 0.20 * _robust_z(bpm_pressure)
        + 0.15 * _robust_z(alternation)
        + 0.10 * _robust_z(syncopation)
        + 0.05 * _robust_z(pat_ent)
    )

    p05 = float(np.percentile(raw, 5))
    p95 = float(np.percentile(raw, 95))
    denom = (p95 - p05) if (p95 - p05) > 1e-9 else 1.0

    out_songs: dict[str, dict] = {}
    for f, r in zip(feats, raw.tolist()):
        d = _clamp01((float(r) - p05) / denom)
        out_songs[f.song_id] = {
            "song_id": f.song_id,
            "course": course,
            "difficulty_score": d,
            "raw_score": float(r),
            "features": {
                "n_slots": f.n_slots,
                "n_notes": f.n_notes,
                "bpm_est": f.bpm_est,
                "notes_per_beat": f.notes_per_beat,
                "p95_notes_per_2beats": f.p95_notes_per_2beats,
                "bpm_pressure": f.bpm_pressure,
                "alternation": f.alternation,
                "syncopation": f.syncopation,
                "pattern_entropy": f.pattern_entropy,
            },
        }

    report = {
        "course": course,
        "n_songs": len(out_songs),
        "raw_p05": p05,
        "raw_p95": p95,
        "songs": out_songs,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"difficulty_{course.lower()}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out_path} songs={len(out_songs)} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

