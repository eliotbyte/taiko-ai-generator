#!/usr/bin/env python3
"""Non-neural chart baseline (OnsetSnap + CascadeOnset) — STEP_08."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from preprocess.audio_feats import HOP, TARGET_SR, onset_envelope  # noqa: E402
from train.dataset import load_unified_index  # noqa: E402
from train.grid import offset_pad, synth_chart_beats, to_padded  # noqa: E402
from train.metrics import ChartEvent, onset_f1, unified_events_to_chart  # noqa: E402
from train.songs import select_m2_songs  # noqa: E402
from chart_parser import BpmSegment  # noqa: E402

TARGET_NPS = {"Easy": 1.35, "Normal": 1.93, "Hard": 3.17, "Oni": 4.71}
TOL_MS = 25.0
MERGE_MS = 30.0


def load_audio(path: Path, offset_sec: float) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    pad = offset_pad(offset_sec)
    if pad > 0:
        y = np.concatenate([np.zeros(int(pad * sr), dtype=y.dtype), y])
    return y, sr


def build_quarter_grid(
    bpm: float, offset_sec: float, duration_sec: float
) -> np.ndarray:
    segs = [BpmSegment(start_sec=offset_sec, bpm=bpm)]
    beats = synth_chart_beats(segs, duration_sec, subdiv=4)
    return np.array([to_padded(t, offset_sec) for t in beats], dtype=np.float64)


def detect_onset_times(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    oenv, oenv_times = onset_envelope(y, sr)
    peaks = librosa.util.peak_pick(
        oenv,
        pre_max=3,
        post_max=3,
        pre_avg=3,
        post_avg=5,
        delta=0.05,
        wait=5,
    )
    times = oenv_times[peaks]
    strength = oenv[peaks]
    return times.astype(np.float64), strength.astype(np.float64)


def spectral_centroid_at(y: np.ndarray, sr: int, t: float) -> float:
    n_fft = 2048
    frame = int(t * sr)
    start = max(0, frame - n_fft // 2)
    seg = y[start : start + n_fft]
    if len(seg) < n_fft:
        seg = np.pad(seg, (0, n_fft - len(seg)))
    c = librosa.feature.spectral_centroid(y=seg, sr=sr, n_fft=n_fft)
    return float(c[0, 0])


def snap_to_grid(times: np.ndarray, grid: np.ndarray, tol: float = 0.05) -> np.ndarray:
    if len(times) == 0 or len(grid) == 0:
        return np.array([], dtype=np.float64)
    snapped = []
    for t in times:
        idx = int(np.argmin(np.abs(grid - t)))
        if abs(grid[idx] - t) <= tol:
            snapped.append(float(grid[idx]))
    return np.array(snapped, dtype=np.float64)


def merge_close(times: np.ndarray, strength: np.ndarray, merge_sec: float) -> tuple[np.ndarray, np.ndarray]:
    if len(times) == 0:
        return times, strength
    order = np.argsort(times)
    times = times[order]
    strength = strength[order]
    kept_t = [times[0]]
    kept_s = [strength[0]]
    for i in range(1, len(times)):
        if times[i] - kept_t[-1] < merge_sec:
            if strength[i] > kept_s[-1]:
                kept_t[-1] = times[i]
                kept_s[-1] = strength[i]
        else:
            kept_t.append(times[i])
            kept_s.append(strength[i])
    return np.array(kept_t), np.array(kept_s)


def apply_density(
    times: np.ndarray,
    strength: np.ndarray,
    duration_sec: float,
    target_nps: float,
) -> np.ndarray:
    if len(times) == 0:
        return times
    max_n = max(1, int(target_nps * duration_sec))
    if len(times) <= max_n:
        return times
    order = np.argsort(-strength)
    keep = order[:max_n]
    return np.sort(times[keep])


def assign_types(y: np.ndarray, sr: int, times: np.ndarray) -> list[str]:
    if len(times) == 0:
        return []
    cents = [spectral_centroid_at(y, sr, t) for t in times]
    med = float(np.median(cents))
    types = ["KA" if c > med else "DON" for c in cents]
    for i in range(1, len(types)):
        if types[i] == types[i - 1]:
            types[i] = "KA" if types[i] == "DON" else "DON"
    return types


def times_to_events(times: np.ndarray, types: list[str]) -> list[ChartEvent]:
    return [ChartEvent(time=float(t), type=tp) for t, tp in zip(times, types)]


def onset_snap(
    y: np.ndarray,
    sr: int,
    *,
    bpm: float,
    offset_sec: float,
    duration_sec: float,
    difficulty: str,
) -> list[ChartEvent]:
    grid = build_quarter_grid(bpm, offset_sec, duration_sec)
    times, strength = detect_onset_times(y, sr)
    times, strength = merge_close(times, strength, MERGE_MS / 1000.0)
    snapped = snap_to_grid(times, grid)
    if len(snapped):
        s_map = {float(t): float(strength[np.argmin(np.abs(times - t))]) for t in snapped}
        snapped = np.array(sorted(s_map.keys()))
        strength = np.array([s_map[t] for t in snapped])
    snapped = apply_density(snapped, strength, duration_sec, TARGET_NPS[difficulty])
    types = assign_types(y, sr, snapped)
    return times_to_events(snapped, types)


def cascade_onset(
    y: np.ndarray,
    sr: int,
    *,
    bpm: float,
    offset_sec: float,
    duration_sec: float,
) -> dict[str, list[ChartEvent]]:
    out: dict[str, list[ChartEvent]] = {}
    prev_times: np.ndarray = np.array([], dtype=np.float64)
    for diff in ("Easy", "Normal", "Hard", "Oni"):
        ev = onset_snap(
            y, sr, bpm=bpm, offset_sec=offset_sec, duration_sec=duration_sec, difficulty=diff
        )
        times = np.array([e.time for e in ev], dtype=np.float64)
        if len(prev_times):
            tol = TOL_MS / 1000.0
            merged = list(prev_times)
            for t in times:
                if not any(abs(t - p) <= tol for p in merged):
                    merged.append(t)
            times = np.sort(np.array(merged))
            types = assign_types(y, sr, times)
            ev = times_to_events(times, types)
        out[diff] = ev
        prev_times = times
    return out


def eval_song(rec: dict, root: Path, *, tier: str = "onset") -> dict[str, dict]:
    audio = root / rec["audio_path"].replace("\\", "/")
    offset = float(rec["offset"])
    duration = float(rec["duration_sec"])
    bpm = float(rec["bpm"])
    y, sr = load_audio(audio, offset)

    if tier == "cascade":
        pred_map = cascade_onset(y, sr, bpm=bpm, offset_sec=offset, duration_sec=duration)
    else:
        pred_map = {
            d: onset_snap(
                y, sr, bpm=bpm, offset_sec=offset, duration_sec=duration, difficulty=d
            )
            for d in ("Easy", "Normal", "Hard", "Oni")
        }

    metrics: dict[str, dict] = {}
    for diff in ("Easy", "Normal", "Hard", "Oni"):
        gt = unified_events_to_chart(rec["difficulties"][diff]["events"], collapse=True)
        m = onset_f1(pred_map[diff], gt, tol_ms=TOL_MS, type_aware=True)
        metrics[diff] = m
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Chart baseline eval")
    ap.add_argument("--tier", choices=("onset", "cascade"), default="onset")
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--out", type=Path, default=_ROOT / "reports" / "baseline_eval_m2.json")
    args = ap.parse_args()

    root = _ROOT
    song_ids = select_m2_songs(split=args.split, limit=args.limit)
    unified = load_unified_index()

    per_song: dict[str, dict] = {}
    agg = {d: {"tp": 0, "fp": 0, "fn": 0} for d in ("Easy", "Normal", "Hard", "Oni")}

    for sid in song_ids:
        rec = unified.get(sid)
        if rec is None:
            continue
        m = eval_song(rec, root, tier=args.tier)
        per_song[sid] = m
        for diff, row in m.items():
            agg[diff]["tp"] += row["tp"]
            agg[diff]["fp"] += row["fp"]
            agg[diff]["fn"] += row["fn"]

    summary: dict[str, dict] = {}
    for diff, t in agg.items():
        prec = t["tp"] / (t["tp"] + t["fp"]) if t["tp"] + t["fp"] else 0.0
        rec = t["tp"] / (t["tp"] + t["fn"]) if t["tp"] + t["fn"] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        summary[diff] = {"f1": f1, "precision": prec, "recall": rec}

    out = {
        "tier": args.tier,
        "split": args.split,
        "n_songs": len(per_song),
        "summary": summary,
        "per_song": per_song,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"tier={args.tier} Normal F1={summary['Normal']['f1']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
