#!/usr/bin/env python3
"""Render beat-aligned SD training/preview images.

Modes:
  stacked — mel band + 4 difficulty strips in one square (legacy presets).
  split_pair — square snake: mel / chart / mask PNGs (split_w8).
  strip_split — full-track horizontal strips (no width cap):
            *_sd_mel.png   = (mel_h × n_slots*cell_w)
            *_sd_chart.png = (4*cell_h × width)
            (no mask file — overlap mask built at window crop)

Audio band encoding (independent channels, not a colormap):
  R = mel dB (mean over slot)
  G = onset strength (max over slot, broadcast across freq)
  B = |Δ mel| temporal flux (mean over slot)

Presets:
  split_w8  — square 1024, cell 8×8
  strip_w32 — strip, cell 32×32, mel_h=128, height_chart=128, width=n_slots*32
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import uuid
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from chart_parser import bpm_timeline_from_file  # noqa: E402
from sd_captions import (  # noqa: E402
    DEFAULT_CHART_STYLE,
    DEFAULT_GENRE_CHUNKS,
    caption_for_song,
    load_jsonl_index,
)
from train.constants import NOTE_CLASSES, NOTE_TO_IDX  # noqa: E402
from train.features import compute_mel_and_onset  # noqa: E402
from train.grid import build_snap_grid  # noqa: E402

COURSES: tuple[str, ...] = ("Easy", "Normal", "Hard", "Oni")

MEL_ENCODING = {
    "R": "mel_db_mean",
    "G": "onset_max_broadcast",
    "B": "abs_delta_mel_mean",
}

# Hard RGB palette — max hue/luma separation for post-diffusion nearest-color decode
NOTE_RGB: dict[str, tuple[int, int, int]] = {
    "REST": (0, 0, 0),  # pure black — inpaint mask defines chart strip
    "DON": (220, 30, 30),
    "KA": (30, 90, 255),
    "DON_BIG": (255, 255, 40),
    "KA_BIG": (40, 255, 40),
    "ROLL_START": (255, 140, 0),
    "ROLL_BIG_START": (255, 255, 255),
    "BALLOON_START": (180, 40, 255),
    "BALLOON_BIG_START": (255, 40, 180),
    "ROLL_END": (120, 80, 40),
    "DON_2P": (140, 0, 0),
    "KA_2P": (0, 180, 180),
    "HIDDEN": (90, 90, 90),
}

IDX_RGB = np.array(
    [NOTE_RGB.get(name, (80, 80, 80)) for name in NOTE_CLASSES],
    dtype=np.uint8,
)


def save_png(path: Path, rgb: np.ndarray) -> None:
    try:
        from PIL import Image
    except ImportError as e:
        raise SystemExit("Pillow required: pip install pillow") from e
    Image.fromarray(rgb, mode="RGB").save(path)


def _norm01(x: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    lo, hi = np.percentile(x, [p_lo, p_hi])
    lo, hi = float(lo), float(hi)
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _slot_edges(sample_times: np.ndarray) -> np.ndarray:
    n_slots = len(sample_times)
    edges = np.empty(n_slots + 1, dtype=np.float64)
    edges[0] = (
        sample_times[0] - (sample_times[1] - sample_times[0]) * 0.5
        if n_slots > 1
        else sample_times[0] - 0.05
    )
    edges[-1] = (
        sample_times[-1] + (sample_times[-1] - sample_times[-2]) * 0.5
        if n_slots > 1
        else sample_times[-1] + 0.05
    )
    if n_slots > 1:
        edges[1:-1] = 0.5 * (sample_times[:-1] + sample_times[1:])
    return edges


def slot_reduce_2d(
    feat: np.ndarray,
    feat_times: np.ndarray,
    sample_times: np.ndarray,
    *,
    reduce: str = "mean",
) -> np.ndarray:
    """feat: (n_feat, n_frames) → (n_feat, n_slots)."""
    n_slots = len(sample_times)
    n_feat, n_frames = feat.shape
    if n_slots == 0:
        return np.zeros((n_feat, 0), dtype=np.float32)
    edges = _slot_edges(sample_times)
    out = np.zeros((n_feat, n_slots), dtype=np.float32)
    for i in range(n_slots):
        i0 = int(np.searchsorted(feat_times, edges[i], side="left"))
        i1 = int(np.searchsorted(feat_times, edges[i + 1], side="right"))
        i0 = max(0, min(i0, n_frames - 1))
        i1 = max(i0 + 1, min(i1, n_frames))
        chunk = feat[:, i0:i1]
        if reduce == "max":
            out[:, i] = chunk.max(axis=1)
        else:
            out[:, i] = chunk.mean(axis=1)
    return out


def slot_reduce_1d(
    feat: np.ndarray,
    feat_times: np.ndarray,
    sample_times: np.ndarray,
    *,
    reduce: str = "max",
) -> np.ndarray:
    """feat: (n_frames,) → (n_slots,)."""
    return slot_reduce_2d(feat[None, :], feat_times, sample_times, reduce=reduce)[0]


def resize_freq(band: np.ndarray, mel_h: int) -> np.ndarray:
    n_mels, n_slots = band.shape
    if n_mels == mel_h:
        return band
    src = np.linspace(0.0, 1.0, n_mels)
    dst = np.linspace(0.0, 1.0, mel_h)
    out = np.zeros((mel_h, n_slots), dtype=np.float32)
    for j in range(n_slots):
        out[:, j] = np.interp(dst, src, band[:, j])
    return out


def build_slot_audio_rgb(
    mel_db: np.ndarray,
    mel_times: np.ndarray,
    onset: np.ndarray,
    sample_times: np.ndarray,
    *,
    mel_h: int,
) -> np.ndarray:
    """(mel_h, n_slots, 3) float01 — R=mel, G=onset, B=|Δmel|."""
    mel01 = _norm01(mel_db)
    delta = np.abs(np.diff(mel_db, axis=1, prepend=mel_db[:, :1]))
    delta01 = _norm01(delta)
    onset01 = _norm01(onset)

    r = slot_reduce_2d(mel01, mel_times, sample_times, reduce="mean")
    b = slot_reduce_2d(delta01, mel_times, sample_times, reduce="mean")
    g1 = slot_reduce_1d(onset01, mel_times, sample_times, reduce="max")

    r = resize_freq(r, mel_h)
    b = resize_freq(b, mel_h)
    g = np.broadcast_to(g1[None, :], (mel_h, g1.shape[0])).copy()

    return np.stack([r, g, b], axis=-1).astype(np.float32)


def build_strip_mel_rgb(
    mel_db: np.ndarray,
    mel_times: np.ndarray,
    onset: np.ndarray,
    sample_times: np.ndarray,
    *,
    cell_w: int,
) -> np.ndarray:
    """Full-res strip mel: (n_mels, n_slots*cell_w, 3) float01.

    Per slot paints ``cell_w`` time samples from the raw mel (no mean→repeat stretch).
    Expects ``mel_db`` already at the desired n_mels (no vertical resize).
    """
    from preprocess.audio_feats import HOP, TARGET_SR

    n_mels, n_frames = mel_db.shape
    n_slots = len(sample_times)
    if n_slots < 1 or cell_w < 1:
        return np.zeros((n_mels, 0, 3), dtype=np.float32)

    mel01 = _norm01(mel_db)
    delta = np.abs(np.diff(mel_db, axis=1, prepend=mel_db[:, :1]))
    delta01 = _norm01(delta)
    onset01 = _norm01(onset)

    edges = _slot_edges(sample_times)
    width = n_slots * cell_w
    out = np.zeros((n_mels, width, 3), dtype=np.float32)
    # frame index via time: nearest
    for si in range(n_slots):
        t0 = float(edges[si])
        t1 = float(edges[si + 1])
        if t1 <= t0:
            t1 = t0 + float(HOP / TARGET_SR)
        for k in range(cell_w):
            t = t0 + (k + 0.5) / cell_w * (t1 - t0)
            fi = int(np.searchsorted(mel_times, t, side="left"))
            if fi >= n_frames:
                fi = n_frames - 1
            elif fi > 0 and abs(mel_times[fi - 1] - t) <= abs(mel_times[fi] - t):
                fi = fi - 1
            x = si * cell_w + k
            out[:, x, 0] = mel01[:, fi]
            out[:, x, 1] = onset01[fi]
            out[:, x, 2] = delta01[:, fi]
    return out


def _wrap_geometry(
    *,
    size: int,
    cell_w: int,
    cell_h: int,
    row_h: int,
    n_courses: int,
    n_slots: int,
    layout: str,
) -> dict:
    chart_h = n_courses * cell_h
    slots_per_row = size // cell_w
    if slots_per_row < 1:
        raise ValueError("cell_w larger than size")
    if size % row_h != 0:
        raise ValueError(f"size={size} must be divisible by row_h={row_h}")
    if layout == "split_pair":
        if row_h != chart_h:
            raise ValueError(
                f"split_pair needs row_h == 4*cell_h ({chart_h}), got row_h={row_h}"
            )
        mel_h = row_h
    elif layout == "stacked":
        if row_h <= chart_h:
            raise ValueError(f"row_h={row_h} <= chart_h={chart_h}")
        mel_h = row_h - chart_h
    else:
        raise ValueError(f"unknown layout {layout!r}")

    max_rows = size // row_h
    n_rows_used = max(1, int(math.ceil(n_slots / slots_per_row))) if n_slots else 0
    if n_rows_used > max_rows:
        raise ValueError(
            f"need {n_rows_used} rows for {n_slots} slots, but canvas fits only {max_rows} "
            f"(size={size}, row_h={row_h}, slots_per_row={slots_per_row})"
        )
    return {
        "chart_h": chart_h,
        "mel_h": mel_h,
        "slots_per_row": slots_per_row,
        "max_rows": max_rows,
        "n_rows_used": n_rows_used,
    }


def _paint_mel_rows(
    canvas: np.ndarray,
    slot_rgb: np.ndarray,
    *,
    n_rows_used: int,
    row_h: int,
    mel_h: int,
    slots_per_row: int,
    n_slots: int,
    cell_w: int,
) -> None:
    if slot_rgb.shape[0] != mel_h:
        chans = [resize_freq(slot_rgb[:, :, c], mel_h) for c in range(3)]
        slot_rgb = np.stack(chans, axis=-1)
    for row in range(n_rows_used):
        y0 = row * row_h
        s0 = row * slots_per_row
        s1 = min(s0 + slots_per_row, n_slots)
        if s0 >= n_slots:
            break
        n = s1 - s0
        band = (np.clip(slot_rgb[:, s0:s1, :], 0.0, 1.0) * 255.0).astype(np.uint8)
        canvas[y0 : y0 + mel_h, 0 : n * cell_w] = np.repeat(band, cell_w, axis=1)


def _paint_chart_rows(
    canvas: np.ndarray,
    note_idx: np.ndarray,
    *,
    n_rows_used: int,
    row_h: int,
    y_base: int,
    slots_per_row: int,
    n_slots: int,
    cell_w: int,
    cell_h: int,
    n_courses: int,
) -> None:
    for row in range(n_rows_used):
        y0 = row * row_h + y_base
        s0 = row * slots_per_row
        s1 = min(s0 + slots_per_row, n_slots)
        if s0 >= n_slots:
            break
        n = s1 - s0
        for ci in range(n_courses):
            colors = IDX_RGB[note_idx[ci, s0:s1]]
            strip = np.repeat(colors[:, None, :], cell_w, axis=1)
            strip = np.repeat(strip[None, :, :, :], cell_h, axis=0)
            strip = strip.reshape(cell_h, n * cell_w, 3)
            ys = y0 + ci * cell_h
            canvas[ys : ys + cell_h, 0 : n * cell_w] = strip


def _paint_mask_rows(
    canvas: np.ndarray,
    *,
    n_rows_used: int,
    row_h: int,
    y_base: int,
    band_h: int,
    slots_per_row: int,
    n_slots: int,
    cell_w: int,
) -> None:
    """White (255) = inpaint region covering used chart timeline; black = keep."""
    white = np.array([255, 255, 255], dtype=np.uint8)
    for row in range(n_rows_used):
        y0 = row * row_h + y_base
        s0 = row * slots_per_row
        s1 = min(s0 + slots_per_row, n_slots)
        if s0 >= n_slots:
            break
        n = s1 - s0
        canvas[y0 : y0 + band_h, 0 : n * cell_w] = white


def pack_image(
    note_idx: np.ndarray,
    slot_rgb: np.ndarray,
    *,
    size: int,
    cell_w: int,
    cell_h: int,
    row_h: int,
    courses: tuple[str, ...] = COURSES,
) -> tuple[np.ndarray, dict]:
    """Stacked: mel + chart strips in one image."""
    if note_idx.ndim != 2:
        raise ValueError(f"note_idx must be (n_courses, n_slots), got {note_idx.shape}")
    n_courses, n_slots = int(note_idx.shape[0]), int(note_idx.shape[1])
    if n_courses != len(courses):
        raise ValueError(f"courses={len(courses)} vs note_idx rows={n_courses}")

    geo = _wrap_geometry(
        size=size,
        cell_w=cell_w,
        cell_h=cell_h,
        row_h=row_h,
        n_courses=n_courses,
        n_slots=n_slots,
        layout="stacked",
    )
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    _paint_mel_rows(
        canvas,
        slot_rgb,
        n_rows_used=geo["n_rows_used"],
        row_h=row_h,
        mel_h=geo["mel_h"],
        slots_per_row=geo["slots_per_row"],
        n_slots=n_slots,
        cell_w=cell_w,
    )
    _paint_chart_rows(
        canvas,
        note_idx,
        n_rows_used=geo["n_rows_used"],
        row_h=row_h,
        y_base=geo["mel_h"],
        slots_per_row=geo["slots_per_row"],
        n_slots=n_slots,
        cell_w=cell_w,
        cell_h=cell_h,
        n_courses=n_courses,
    )
    meta = {
        "layout": "stacked",
        "size": size,
        "cell_w": cell_w,
        "cell_h": cell_h,
        "courses": list(courses),
        "n_courses": n_courses,
        "slots_per_row": geo["slots_per_row"],
        "n_rows": geo["n_rows_used"],
        "max_rows": geo["max_rows"],
        "row_h": row_h,
        "mel_h": geo["mel_h"],
        "chart_h": geo["chart_h"],
        "n_slots": n_slots,
        "mel_encoding": MEL_ENCODING,
    }
    return canvas, meta


def pack_split_pair(
    note_idx: np.ndarray,
    slot_rgb: np.ndarray,
    *,
    size: int,
    cell_w: int,
    cell_h: int,
    row_h: int,
    courses: tuple[str, ...] = COURSES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Mel-only + chart-on-black + inpaint mask. row_h must equal 4*cell_h.

    Mask: white over used chart pixels (full track length), black elsewhere.
    """
    if note_idx.ndim != 2:
        raise ValueError(f"note_idx must be (n_courses, n_slots), got {note_idx.shape}")
    n_courses, n_slots = int(note_idx.shape[0]), int(note_idx.shape[1])
    if n_courses != len(courses):
        raise ValueError(f"courses={len(courses)} vs note_idx rows={n_courses}")

    geo = _wrap_geometry(
        size=size,
        cell_w=cell_w,
        cell_h=cell_h,
        row_h=row_h,
        n_courses=n_courses,
        n_slots=n_slots,
        layout="split_pair",
    )
    mel_img = np.zeros((size, size, 3), dtype=np.uint8)
    chart_img = np.zeros((size, size, 3), dtype=np.uint8)
    mask_img = np.zeros((size, size, 3), dtype=np.uint8)
    _paint_mel_rows(
        mel_img,
        slot_rgb,
        n_rows_used=geo["n_rows_used"],
        row_h=row_h,
        mel_h=geo["mel_h"],
        slots_per_row=geo["slots_per_row"],
        n_slots=n_slots,
        cell_w=cell_w,
    )
    _paint_chart_rows(
        chart_img,
        note_idx,
        n_rows_used=geo["n_rows_used"],
        row_h=row_h,
        y_base=0,
        slots_per_row=geo["slots_per_row"],
        n_slots=n_slots,
        cell_w=cell_w,
        cell_h=cell_h,
        n_courses=n_courses,
    )
    _paint_mask_rows(
        mask_img,
        n_rows_used=geo["n_rows_used"],
        row_h=row_h,
        y_base=0,
        band_h=geo["chart_h"],
        slots_per_row=geo["slots_per_row"],
        n_slots=n_slots,
        cell_w=cell_w,
    )
    meta = {
        "layout": "split_pair",
        "size": size,
        "width": size,
        "height": size,
        "cell_w": cell_w,
        "cell_h": cell_h,
        "courses": list(courses),
        "n_courses": n_courses,
        "slots_per_row": geo["slots_per_row"],
        "n_rows": geo["n_rows_used"],
        "max_rows": geo["max_rows"],
        "row_h": row_h,
        "mel_h": geo["mel_h"],
        "chart_h": geo["chart_h"],
        "n_slots": n_slots,
        "mel_encoding": MEL_ENCODING,
        "mask_convention": "white=inpaint chart region, black=keep",
    }
    return mel_img, chart_img, mask_img, meta


def pack_strip_split(
    note_idx: np.ndarray,
    mel_rgb: np.ndarray,
    *,
    cell_w: int,
    cell_h: int,
    courses: tuple[str, ...] = COURSES,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Full-track horizontal strips. Width = n_slots * cell_w (no cap).

    ``mel_rgb`` is already (mel_h, width, 3) float01 from ``build_strip_mel_rgb``
    (native time samples — not slot-mean + repeat).
    """
    if note_idx.ndim != 2:
        raise ValueError(f"note_idx must be (n_courses, n_slots), got {note_idx.shape}")
    n_courses, n_slots = int(note_idx.shape[0]), int(note_idx.shape[1])
    if n_courses != len(courses):
        raise ValueError(f"courses={len(courses)} vs note_idx rows={n_courses}")
    if n_slots < 1:
        raise ValueError("n_slots < 1")

    chart_h = n_courses * cell_h
    width = n_slots * cell_w
    mel_h = int(mel_rgb.shape[0])
    if mel_rgb.shape[1] != width:
        raise ValueError(f"mel_rgb width {mel_rgb.shape[1]} != slots*cell_w {width}")

    mel_img = (np.clip(mel_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    chart_img = np.zeros((chart_h, width, 3), dtype=np.uint8)

    # Notes are discrete per slot — horizontal repeat is correct (not a spectrogram).
    for ci in range(n_courses):
        colors = IDX_RGB[note_idx[ci, :n_slots]]
        strip = np.repeat(colors[:, None, :], cell_w, axis=1)
        strip = np.repeat(strip[None, :, :, :], cell_h, axis=0)
        strip = strip.reshape(cell_h, width, 3)
        chart_img[ci * cell_h : (ci + 1) * cell_h, :] = strip

    meta = {
        "layout": "strip_split",
        "size": width,  # legacy: playhead code used size as square edge
        "width": width,
        "height": mel_h + chart_h,
        "cell_w": cell_w,
        "cell_h": cell_h,
        "courses": list(courses),
        "n_courses": n_courses,
        "slots_per_row": n_slots,
        "n_rows": 1,
        "max_rows": 1,
        "row_h": chart_h,
        "mel_h": mel_h,
        "chart_h": chart_h,
        "n_slots": n_slots,
        "mel_encoding": {
            **MEL_ENCODING,
            "time": "per_pixel_within_slot",
            "freq": "native_n_mels_no_resize",
        },
        "mask_convention": "none_on_disk; overlap mask at window crop",
    }
    return mel_img, chart_img, meta


def load_unified_rec(unified_path: Path, song_id: str) -> dict:
    with unified_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["id"] == song_id:
                return rec
    raise KeyError(f"song {song_id!r} not in unified")


def render_one(
    *,
    song_id: str,
    audio_path: Path,
    gt_tja: Path,
    offset_sec: float,
    size: int,
    cell_w: int,
    cell_h: int,
    row_h: int,
    unified_path: Path | None = None,
    layout: str = "stacked",
    courses: tuple[str, ...] = COURSES,
    rec: dict | None = None,
    mel_h: int | None = None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None, dict]:
    """Returns (mel_img|None, chart_or_stacked_img, mask_img|None, meta).

    stacked → (None, stacked_img, None, meta)
    split_pair → (mel_img, chart_img, mask_img, meta)
    strip_split → (mel_img, chart_img, None, meta) full-width strips
    """
    import librosa

    from preprocess.audio_feats import TARGET_SR

    if rec is None:
        if unified_path is None:
            raise ValueError("unified_path or rec required")
        rec = load_unified_rec(unified_path, song_id)
    diffs = rec.get("difficulties") or {}
    segments = bpm_timeline_from_file(gt_tja)

    # Match player: media = chart - offset (unpadded audio).
    y, sr = librosa.load(str(audio_path), sr=TARGET_SR, mono=True)
    audio_dur = float(len(y) / sr)
    duration_chart = audio_dur + float(offset_sec)
    for course in courses:
        ev = (diffs.get(course) or {}).get("events") or []
        if ev:
            duration_chart = max(duration_chart, float(max(e["time"] for e in ev)) + 0.5)

    label_rows: list[np.ndarray] = []
    chart_times: np.ndarray | None = None
    for course in courses:
        ev = list((diffs.get(course) or {}).get("events") or [])
        slots = build_snap_grid(
            ev,
            segments,
            offset_sec=offset_sec,
            duration_sec=duration_chart,
        )
        idx = np.array([s.note_idx for s in slots], dtype=np.int64)
        times = np.array([s.chart_time for s in slots], dtype=np.float32)
        if chart_times is None:
            chart_times = times
        elif len(times) != len(chart_times):
            n = len(chart_times)
            if len(idx) < n:
                pad = np.zeros(n - len(idx), dtype=np.int64)
                idx = np.concatenate([idx, pad])
            else:
                idx = idx[:n]
        label_rows.append(idx)

    assert chart_times is not None
    note_idx = np.stack(label_rows, axis=0)

    media_times = chart_times - float(offset_sec)
    chart_h = len(courses) * cell_h
    if layout == "strip_split":
        use_mel_h = int(mel_h if mel_h is not None else 128)
        # Mel at target n_mels directly (no 80→128 freq stretch) + per-pixel time.
        import librosa
        from preprocess.audio_feats import HOP, N_FFT

        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=use_mel_h, power=2.0
        )
        mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
        oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP).astype(
            np.float32
        )
        mel_times = librosa.frames_to_time(
            np.arange(mel_db.shape[1]), sr=sr, hop_length=HOP
        ).astype(np.float32)
        mel_rgb = build_strip_mel_rgb(
            mel_db, mel_times, oenv, media_times, cell_w=cell_w
        )
        mel_img, chart_img, meta = pack_strip_split(
            note_idx,
            mel_rgb,
            cell_w=cell_w,
            cell_h=cell_h,
            courses=courses,
        )
        primary = chart_img
        secondary = mel_img
        mask = None
    else:
        mel_db, mel_times, oenv, _ot = compute_mel_and_onset(y, sr)
        if layout == "split_pair":
            use_mel_h = row_h
        else:
            use_mel_h = row_h - chart_h
        slot_rgb = build_slot_audio_rgb(
            mel_db, mel_times, oenv, media_times, mel_h=use_mel_h
        )
        if layout == "split_pair":
            mel_img, chart_img, mask_img, meta = pack_split_pair(
                note_idx,
                slot_rgb,
                size=size,
                cell_w=cell_w,
                cell_h=cell_h,
                row_h=row_h,
                courses=courses,
            )
            primary = chart_img
            secondary = mel_img
            mask = mask_img
        else:
            stacked, meta = pack_image(
                note_idx,
                slot_rgb,
                size=size,
                cell_w=cell_w,
                cell_h=cell_h,
                row_h=row_h,
                courses=courses,
            )
            primary = stacked
            secondary = None
            mask = None

    meta["song_id"] = song_id
    meta["offset_sec"] = float(offset_sec)
    meta["chart_times"] = chart_times.tolist()
    return secondary, primary, mask, meta


def main() -> None:
    presets = {
        # capacity ≈ max_rows * (size/cell_w); longest golden ~3000 slots
        "w2h8": {
            "cell_w": 2,
            "cell_h": 8,
            "row_h": 128,
            "layout": "stacked",
        },
        "w4h4": {
            "cell_w": 4,
            "cell_h": 4,
            "row_h": 64,
            "layout": "stacked",
        },
        "w8h4": {
            "cell_w": 8,
            "cell_h": 4,
            "row_h": 32,
            "layout": "stacked",
        },
        # mel + chart as separate PNGs; hit = 8×8 = 1 VAE latent cell
        "split_w8": {
            "cell_w": 8,
            "cell_h": 8,
            "row_h": 32,
            "layout": "split_pair",
            "mel_h": None,
        },
        # full-width strip: cell_h=32 (4 courses→128), cell_w=8 (1 latent), mel_h=128
        "strip_w32": {
            "cell_w": 8,
            "cell_h": 32,
            "row_h": 128,
            "layout": "strip_split",
            "mel_h": 128,
        },
    }
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--golden-dir",
        type=Path,
        default=_ROOT / "workspace" / "train" / "outputs" / "v09" / "golden",
        help="Output dir for rendered assets (and player manifest for square layouts).",
    )
    ap.add_argument(
        "--source-manifest",
        type=Path,
        default=None,
        help="Song list JSON. Default: <golden-dir>/manifest.json. "
        "For strip_mock use golden manifest as source and a separate --golden-dir out.",
    )
    ap.add_argument("--unified", type=Path, default=_ROOT / "workspace" / "data" / "unified.jsonl")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument(
        "--preset",
        choices=[*presets, "custom"],
        default="custom",
        help="Layout preset (overrides cell-w/h, row-h, layout unless custom).",
    )
    ap.add_argument("--cell-w", type=int, default=2)
    ap.add_argument("--cell-h", type=int, default=8, help="Height per difficulty strip")
    ap.add_argument(
        "--row-h",
        type=int,
        default=128,
        help="Fixed row height (square layouts). size must be divisible by row_h.",
    )
    ap.add_argument(
        "--mel-h",
        type=int,
        default=0,
        help="Mel band height for strip_split (0 = preset/default 128).",
    )
    ap.add_argument(
        "--layout",
        choices=["stacked", "split_pair", "strip_split"],
        default="stacked",
        help="stacked=one PNG; split_pair=square snake; strip_split=full-width strips",
    )
    ap.add_argument(
        "--genre-chunks",
        type=Path,
        default=DEFAULT_GENRE_CHUNKS,
        help="Precomputed MusiCNN per-chunk tags (genre_chunks.jsonl)",
    )
    ap.add_argument(
        "--chart-style",
        type=Path,
        default=DEFAULT_CHART_STYLE,
        help="chart_style.jsonl (dominant_genre, bpmchange)",
    )
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.preset != "custom":
        p = presets[args.preset]
        args.cell_w = p["cell_w"]
        args.cell_h = p["cell_h"]
        args.row_h = p["row_h"]
        args.layout = p["layout"]
        if p.get("mel_h") is not None and not args.mel_h:
            args.mel_h = int(p["mel_h"])

    chart_h = len(COURSES) * args.cell_h
    if args.layout == "strip_split":
        mel_h = int(args.mel_h) if args.mel_h else 128
        print(
            f"layout preset={args.preset} mode={args.layout} "
            f"cell={args.cell_w}x{args.cell_h} mel_h={mel_h} chart_h={chart_h} "
            f"width=n_slots*{args.cell_w} (no cap)",
            flush=True,
        )
    else:
        mel_h = args.row_h if args.layout == "split_pair" else args.row_h - chart_h
        slots_per_row = args.size // args.cell_w
        max_rows = args.size // args.row_h
        print(
            f"layout preset={args.preset} mode={args.layout} size={args.size} "
            f"cell={args.cell_w}x{args.cell_h} row_h={args.row_h} "
            f"mel_h={mel_h} chart_h={chart_h} "
            f"slots/row={slots_per_row} max_rows={max_rows} "
            f"capacity={slots_per_row * max_rows}",
            flush=True,
        )
        if args.size % args.row_h != 0:
            raise SystemExit(f"--size {args.size} must be divisible by --row-h {args.row_h}")
        if args.layout == "split_pair":
            if args.row_h != chart_h:
                raise SystemExit(
                    f"split_pair requires row_h == 4*cell_h ({chart_h}), got {args.row_h}"
                )
        else:
            if args.row_h <= chart_h:
                raise SystemExit(f"--row-h {args.row_h} must be > chart_h={chart_h}")
            if mel_h < 1:
                raise SystemExit(f"mel_h={mel_h} invalid")

    genre_index = load_jsonl_index(args.genre_chunks)
    style_index = load_jsonl_index(args.chart_style)
    print(
        f"captions: genre_chunks={len(genre_index)} chart_style={len(style_index)}",
        flush=True,
    )

    source_manifest = args.source_manifest or (args.golden_dir / "manifest.json")
    if not source_manifest.is_file():
        raise SystemExit(f"source manifest not found: {source_manifest}")
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    # Never truncate the on-disk player manifest: --limit only selects which entries to re-render.
    render_entries = [dict(e) for e in (manifest[: args.limit] if args.limit else manifest)]
    # TJA lives next to the source manifest (golden), not in strip out dirs.
    tja_root = source_manifest.parent

    # strip_split: UUID filenames + id_map.json only (no player manifest / tja in out)
    use_uuid = args.layout == "strip_split"
    id_map_path = args.golden_dir / "id_map.json"
    by_uuid: dict[str, dict] = {}
    song_to_uuid: dict[str, str] = {}
    if use_uuid and id_map_path.is_file():
        raw = json.loads(id_map_path.read_text(encoding="utf-8"))
        by_uuid = {str(k): v for k, v in (raw.get("by_uuid") or raw).items() if isinstance(v, dict)}
        song_to_uuid = {
            str(v["song_id"]): str(k) for k, v in by_uuid.items() if v.get("song_id")
        }

    args.golden_dir.mkdir(parents=True, exist_ok=True)

    for i, entry in enumerate(render_entries):
        sid = entry["id"]
        slug = sid.replace("/", "__").replace("\\", "__")
        stem = song_to_uuid.get(sid) or entry.get("uuid")
        if use_uuid:
            if not stem:
                stem = str(uuid.uuid4())
                song_to_uuid[sid] = stem
            entry["uuid"] = stem
        else:
            stem = slug

        audio = _ROOT / entry["audio"].replace("\\", "/")
        gt_name = Path(entry["gt_tja"].replace("golden/", "")).name
        gt_tja = tja_root / gt_name
        if not gt_tja.is_file():
            alt = tja_root / f"{slug}_gt.tja"
            if alt.is_file():
                gt_tja = alt
        offset = float(entry.get("offset", 0.0))
        print(
            f"[{i + 1}/{len(render_entries)}] {sid}".encode("ascii", "replace").decode("ascii")
            + (f" uuid={stem}" if use_uuid else ""),
            flush=True,
        )
        mel_img, primary, mask_img, meta = render_one(
            song_id=sid,
            audio_path=audio,
            gt_tja=gt_tja,
            offset_sec=offset,
            size=args.size,
            cell_w=args.cell_w,
            cell_h=args.cell_h,
            row_h=args.row_h,
            unified_path=args.unified,
            layout=args.layout,
            mel_h=mel_h if args.layout == "strip_split" else None,
        )
        # Strip samples get span tag (full track = 0-1; window crops set fraction later).
        span = (0.0, 1.0) if args.layout == "strip_split" else None
        cap = caption_for_song(
            sid,
            bpm=float(entry["bpm"]) if entry.get("bpm") is not None else None,
            genre_index=genre_index,
            style_index=style_index,
            span=span,
        )
        meta["preset"] = args.preset
        meta["sd_caption"] = cap["caption"]
        meta["sd_tags"] = cap["tags"]
        meta["sd_caption_format"] = cap["format"]
        if use_uuid:
            meta["uuid"] = stem
        if span is not None:
            meta["span"] = [0.0, 1.0]
        meta_name = f"{stem}_sd_meta.json"
        (args.golden_dir / meta_name).write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        caption_name = f"{stem}_sd_caption.txt"
        (args.golden_dir / caption_name).write_text(cap["caption"] + "\n", encoding="utf-8")
        entry["sd_meta"] = f"golden/{meta_name}"
        entry["sd_caption"] = cap["caption"]
        entry["sd_caption_txt"] = f"golden/{caption_name}"

        if args.layout == "strip_split":
            assert mel_img is not None
            mel_name = f"{stem}_sd_mel.png"
            chart_name = f"{stem}_sd_chart.png"
            save_png(args.golden_dir / mel_name, mel_img)
            save_png(args.golden_dir / chart_name, primary)
            entry["sd_mel_png"] = f"golden/{mel_name}"
            entry["sd_chart_png"] = f"golden/{chart_name}"
            entry["sd_gt_png"] = entry["sd_chart_png"]
            entry.pop("sd_mask_png", None)
            entry.pop("sd_preds", None)
            entry.pop("sd_pred_default", None)
            by_uuid[stem] = {
                "song_id": sid,
                "title": entry.get("title"),
                "uuid": stem,
                "mel": mel_name,
                "chart": chart_name,
                "caption": caption_name,
                "meta": meta_name,
            }
            # drop legacy slug-named leftovers if any
            for suffix in (
                "_sd_mel.png",
                "_sd_chart.png",
                "_sd_mask.png",
                "_sd_meta.json",
                "_sd_caption.txt",
                "_gt.tja",
                "_pred.tja",
            ):
                stale = args.golden_dir / f"{slug}{suffix}"
                if stale.is_file():
                    stale.unlink()
        elif args.layout == "split_pair":
            assert mel_img is not None and mask_img is not None
            mel_name = f"{stem}_sd_mel.png"
            chart_name = f"{stem}_sd_chart.png"
            mask_name = f"{stem}_sd_mask.png"
            save_png(args.golden_dir / mel_name, mel_img)
            save_png(args.golden_dir / chart_name, primary)
            save_png(args.golden_dir / mask_name, mask_img)
            entry["sd_mel_png"] = f"golden/{mel_name}"
            entry["sd_chart_png"] = f"golden/{chart_name}"
            entry["sd_mask_png"] = f"golden/{mask_name}"
            entry["sd_gt_png"] = entry["sd_chart_png"]
            entry.pop("sd_preds", None)
            entry.pop("sd_pred_default", None)
        else:
            png_name = f"{stem}_sd_gt.png"
            save_png(args.golden_dir / png_name, primary)
            entry["sd_gt_png"] = f"golden/{png_name}"
            entry.pop("sd_mel_png", None)
            entry.pop("sd_chart_png", None)
            entry.pop("sd_mask_png", None)

        w = meta.get("width", meta.get("size"))
        print(
            f"  slots={meta['n_slots']} rows={meta['n_rows']}/{meta['max_rows']} "
            f"w={w} mel_h={meta['mel_h']} chart_h={meta['chart_h']} "
            f"cell={meta['cell_w']}x{meta['cell_h']} layout={meta['layout']}",
            flush=True,
        )
        print(f"  caption: {cap['caption']}", flush=True)

    if use_uuid:
        # Training-style out: id_map only — no player manifest.json / tja
        id_map_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "by_uuid": by_uuid,
                    "by_song_id": {v["song_id"]: k for k, v in by_uuid.items()},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        stale_man = args.golden_dir / "manifest.json"
        if stale_man.is_file() and source_manifest.resolve() != stale_man.resolve():
            stale_man.unlink()
        print(
            f"done rendered={len(render_entries)} id_map={len(by_uuid)} -> {args.golden_dir}",
            flush=True,
        )
    else:
        # Player golden: merge rendered fields back into full manifest by id
        by_id = {e["id"]: e for e in render_entries}
        for i, entry in enumerate(manifest):
            if entry["id"] in by_id:
                manifest[i] = by_id[entry["id"]]
        out_manifest = args.golden_dir / "manifest.json"
        out_manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"done rendered={len(render_entries)} manifest={len(manifest)} -> {args.golden_dir}",
            flush=True,
        )


if __name__ == "__main__":
    main()
