"""Per-song grid + labels + log-mel, and the on-disk cache format.

Times are seconds on the audio file timeline (first measure at -OFFSET, see chart_parser).
Grid: 16th-note slots synthesized from the TJA BPM timeline, phase counted per BPM segment.

Labels per course, one int8 per slot:
    0 = rest, 1 = DON, 2 = KA (BIG folded in, `big` stored separately),
   -1 = ignore (roll/balloon span, slot outside course).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_WS = Path(__file__).resolve().parents[1]
ROOT = _WS.parent
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from chart_parser import BpmSegment  # noqa: E402
from train.grid import load_bpm_timeline, offset_pad  # noqa: E402

COURSES: tuple[str, ...] = ("Easy", "Normal", "Hard", "Oni")
SUBDIV = 4  # slots per beat
SR = 22050
HOP = 220  # ~10 ms
N_FFT = 1024
N_MELS = 80
FPS = SR / HOP

REST, DON, KA, IGNORE = 0, 1, 2, -1
_HIT = {"DON": (DON, 0), "KA": (KA, 0), "DON_BIG": (DON, 1), "KA_BIG": (KA, 1)}
_SPAN_START = {"ROLL_START", "ROLL_BIG_START", "BALLOON_START", "BALLOON_BIG_START"}
SNAP_TOL = 0.45  # fraction of slot period

CACHE_DIR = _WS / "cache" / "slotnet"
UNIFIED = _WS / "data" / "unified.jsonl"
HOLDOUT = _WS / "data" / "test_holdout.json"


@dataclass
class SongGrid:
    times: np.ndarray  # [S] float64, audio seconds
    subdiv: np.ndarray  # [S] int8, 0..3 position inside beat
    beat: np.ndarray  # [S] int8, 0..3 beat inside (assumed 4/4) bar
    bpm: np.ndarray  # [S] float32 local BPM
    labels: np.ndarray  # [C, S] int8
    big: np.ndarray  # [C, S] int8
    lost_frac: np.ndarray  # [C] share of hit events that did not snap to a free slot (nan: no course)


def segments_for(rec: dict) -> list[BpmSegment]:
    segs = load_bpm_timeline(ROOT / rec["tja_path"])
    if not segs:
        segs = [BpmSegment(start_sec=-float(rec["offset"]), bpm=float(rec["bpm"]))]
    return segs


def synth_grid(segments: list[BpmSegment], end_sec: float) -> tuple[np.ndarray, ...]:
    times, subdiv, beat, bpm = [], [], [], []
    for i, seg in enumerate(segments):
        t_end = segments[i + 1].start_sec if i + 1 < len(segments) else end_sec
        period = 60.0 / seg.bpm / SUBDIV
        n = max(0, int(np.ceil((t_end - seg.start_sec) / period - 1e-9)))
        k = np.arange(n)
        times.append(seg.start_sec + k * period)
        subdiv.append(k % SUBDIV)
        beat.append((k // SUBDIV) % 4)
        bpm.append(np.full(n, seg.bpm))
    cat = np.concatenate
    return (
        cat(times).astype(np.float64),
        cat(subdiv).astype(np.int8),
        cat(beat).astype(np.int8),
        cat(bpm).astype(np.float32),
    )


def snap_course(events: list[dict], times: np.ndarray, bpm: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Nearest-slot snap. Returns labels, big flags, share of hits lost."""
    n = len(times)
    labels = np.zeros(n, dtype=np.int8)
    big = np.zeros(n, dtype=np.int8)
    if n == 0:
        return labels, big, float("nan")
    tol = SNAP_TOL * 60.0 / bpm / SUBDIV
    n_hit = lost = 0
    span_from: int | None = None
    for ev in sorted(events, key=lambda e: e["time"]):
        t = float(ev["time"])
        j = int(np.searchsorted(times, t))
        cands = [c for c in (j - 1, j) if 0 <= c < n]
        if not cands:
            if ev["type"] in _HIT:
                n_hit += 1
                lost += 1
            continue
        c = min(cands, key=lambda c: abs(times[c] - t))
        ok = abs(times[c] - t) <= tol[c]
        typ = ev["type"]
        if typ in _HIT:
            n_hit += 1
            if not ok or labels[c] != REST:
                lost += 1
                continue
            labels[c], big[c] = _HIT[typ]
        elif typ in _SPAN_START:
            span_from = c
        elif typ == "ROLL_END" and span_from is not None:
            labels[span_from : c + 1] = IGNORE
            span_from = None
    if span_from is not None:
        labels[span_from:] = IGNORE
    return labels, big, (lost / n_hit if n_hit else 0.0)


def song_grid(rec: dict) -> SongGrid:
    segs = segments_for(rec)
    times, subdiv, beat, bpm = synth_grid(segs, float(rec["duration_sec"]))
    c_n = len(COURSES)
    labels = np.full((c_n, len(times)), IGNORE, dtype=np.int8)
    big = np.zeros((c_n, len(times)), dtype=np.int8)
    lost = np.full(c_n, np.nan, dtype=np.float32)
    for ci, course in enumerate(COURSES):
        d = rec["difficulties"].get(course)
        if not d or not d.get("events"):
            continue
        labels[ci], big[ci], lost[ci] = snap_course(d["events"], times, bpm)
    return SongGrid(times, subdiv, beat, bpm, labels, big, lost)


def log_mel(y: np.ndarray) -> np.ndarray:
    import librosa

    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)
    db = librosa.power_to_db(m, ref=np.max, top_db=80.0)  # [-80, 0]
    return ((db + 40.0) / 40.0).T.astype(np.float32)  # [T, 80], ~[-1, 1]


def load_audio(rec: dict) -> tuple[np.ndarray, float]:
    """Mono 22.05 kHz; prepends silence when the first measure is before audio start."""
    import librosa

    y, _ = librosa.load(ROOT / rec["audio_path"], sr=SR, mono=True)
    pad = offset_pad(float(rec["offset"]))
    if pad > 0:
        y = np.concatenate([np.zeros(int(round(pad * SR)), dtype=y.dtype), y])
    return y, pad


def onset_curve(mel: np.ndarray) -> np.ndarray:
    """Spectral flux on the cached mel, z-scored. [T]"""
    flux = np.maximum(np.diff(mel, axis=0, prepend=mel[:1]), 0.0).sum(axis=1)
    return (flux - flux.mean()) / (flux.std() + 1e-6)


def alignment_z(onset: np.ndarray, frames: np.ndarray, max_jitter: int = 4) -> float:
    """Mean onset z at note frames, best within ±max_jitter frames (detector latency)."""
    if len(frames) < 20:
        return float("nan")
    best = -np.inf
    for d in range(-max_jitter, max_jitter + 1):
        f = frames + d
        f = f[(f >= 0) & (f < len(onset))]
        if len(f):
            best = max(best, float(onset[f].mean()))
    return best


def song_key(song_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in song_id)


def load_records() -> list[dict]:
    with UNIFIED.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def holdout_ids() -> tuple[set[str], set[str]]:
    d = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    return set(d["all_holdout_ids"]), set(d["golden_ids"])
