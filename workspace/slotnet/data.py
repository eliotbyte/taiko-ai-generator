"""Per-song tick grids + labels + log-mel, and the on-disk cache format.

Times are seconds on the audio file timeline (first measure at -OFFSET, see chart_parser).
Grid: tickchart.TickChart per course — the course's own measures (#MEASURE, #BPMCHANGE,
#DELAY respected), 12 ticks per quarter beat.

Labels per tick: tickchart.CLASSES (0 REST, 1 DON, 2 KA, 3 DON_BIG, 4 KA_BIG, 5 ROLL,
6 ROLL_BIG, 7 BALLOON, 8 BALLOON_BIG, 9 END); -1 = tick outside the audio.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_WS = Path(__file__).resolve().parents[1]
ROOT = _WS.parent
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from tickchart import CLASSES, TICKS_PER_BEAT, TickChart, parse_courses  # noqa: E402,F401
from train.grid import offset_pad  # noqa: E402

COURSES: tuple[str, ...] = ("Easy", "Normal", "Hard", "Oni", "Edit")  # Edit = Ura, in ~14% of songs
N_CLASSES = len(CLASSES)  # 10, REST included
N_TYPES = N_CLASSES - 1  # event types predicted by the type head (labels 1..9)
MAX_BEAT = 8  # beat-in-bar index is clipped to this many embeddings
MAX_LEVEL = 10  # TJA course LEVEL (stars), clipped; 0 = unknown
IGNORE = -1
HIT_LABELS = (1, 2, 3, 4)

SR = 22050
HOP = 220  # ~10 ms
N_FFT = 1024
N_MELS = 80
FPS = SR / HOP

CACHE_DIR = _WS / "cache" / "slotnet3"
MERT_DIR = _WS / "cache" / "mert"  # slotnet/mert_cache.py
DRUMS_DIR = _WS / "cache" / "drums"  # slotnet/drums_cache.py
UNIFIED = _WS / "data" / "unified.jsonl"
HOLDOUT = _WS / "data" / "test_holdout.json"


def course_charts(rec: dict) -> dict[str, TickChart]:
    return parse_courses(ROOT / rec["tja_path"])


def log_mel(y: np.ndarray) -> np.ndarray:
    import librosa

    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)
    db = librosa.power_to_db(m, ref=np.max, top_db=80.0)  # [-80, 0]
    return ((db + 40.0) / 40.0).T.astype(np.float32)  # [T, 80], ~[-1, 1]


def load_audio(rec: dict, sr: int = SR) -> tuple[np.ndarray, float]:
    """Mono (22.05 kHz by default); prepends silence when the first measure is before audio start."""
    import librosa

    y, _ = librosa.load(ROOT / rec["audio_path"], sr=sr, mono=True)
    pad = offset_pad(float(rec["offset"]))
    if pad > 0:
        y = np.concatenate([np.zeros(int(round(pad * sr)), dtype=y.dtype), y])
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


def song_key(rec: dict) -> str:
    """Cache folder name. From the TJA path: unified `id` is per folder and is not unique
    (cover/original versions share a folder)."""
    import hashlib

    rel = rec["tja_path"].replace("\\", "/").removeprefix("dataset/ESE/").removesuffix(".tja")
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in rel)[:80]
    return f"{safe}_{hashlib.sha1(rel.encode('utf-8')).hexdigest()[:8]}"


def load_records() -> list[dict]:
    with UNIFIED.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def holdout_ids() -> tuple[set[str], set[str]]:
    d = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    return set(d["all_holdout_ids"]), set(d["golden_ids"])
