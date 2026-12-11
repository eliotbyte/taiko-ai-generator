"""Offline MERT tape cache — stitch overlapping 5s windows @ 75 Hz."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .chunk_cache import UNIFIED_PATH, _safe_song_id

_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = _ROOT / "workspace" / "cache" / "mert"
CACHE_VERSION = 1

MERT_MODEL_ID = "m-a-p/MERT-v1-95M"
MERT_SR = 24_000
MERT_HZ = 75.0
MERT_DIM = 768
CHUNK_SEC = 5.0
HOP_SEC = 3.5
DISCARD_SEC = 0.75


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.is_file() else 0.0


def cache_path(song_id: str) -> Path:
    return CACHE_DIR / f"{_safe_song_id(song_id)}.npz"


def source_fingerprint(rec: dict, root: Path) -> dict[str, object]:
    audio = root / rec["audio_path"].replace("\\", "/")
    tja = root / rec["tja_path"].replace("\\", "/")
    return {
        "v": CACHE_VERSION,
        "model": MERT_MODEL_ID,
        "mert_sr": MERT_SR,
        "chunk_sec": CHUNK_SEC,
        "hop_sec": HOP_SEC,
        "discard_sec": DISCARD_SEC,
        "audio_mtime": _mtime(audio),
        "tja_mtime": _mtime(tja),
        "unified_mtime": _mtime(UNIFIED_PATH),
    }


def fingerprint_matches(cached: dict[str, object], current: dict[str, object]) -> bool:
    return all(cached.get(k) == current.get(k) for k in current)


def load_mert_tape(
    song_id: str,
    rec: dict,
    root: Path,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (mert_tape [T,768] fp16, audio_times [T] float32) or None if stale/missing."""
    path = cache_path(song_id)
    if not path.is_file():
        return None
    fp = source_fingerprint(rec, root)
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if not fingerprint_matches(meta, fp):
                return None
            tape = np.asarray(z["mert_tape"])
            times = np.asarray(z["audio_times"], dtype=np.float32)
            return tape, times
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def save_mert_tape(
    song_id: str,
    rec: dict,
    root: Path,
    mert_tape: np.ndarray,
    audio_times: np.ndarray,
) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = cache_path(song_id)
    fp = source_fingerprint(rec, root)
    meta = {**fp, "mmap": True}
    np.savez(
        path,
        mert_tape=mert_tape.astype(np.float16),
        audio_times=audio_times.astype(np.float32),
        meta=np.array(json.dumps(meta)),
    )
    return path


def slice_mert_tape(
    mert_tape: np.ndarray,
    audio_times: np.ndarray,
    t_start: float,
    t_end: float,
    *,
    max_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice tape for chart window [t_start, t_end] (padded timeline seconds).

    Returns (latent [T_c, 768], times [T_c], mask [T_c] bool).
    """
    if len(audio_times) == 0:
        latent = np.zeros((0, MERT_DIM), dtype=np.float32)
        return latent, audio_times, np.zeros(0, dtype=bool)

    i0 = int(np.searchsorted(audio_times, t_start, side="left"))
    i1 = int(np.searchsorted(audio_times, t_end, side="right"))
    latent = np.asarray(mert_tape[i0:i1], dtype=np.float32)
    times = np.asarray(audio_times[i0:i1], dtype=np.float32)
    n = len(times)

    if max_frames is None:
        mask = np.ones(n, dtype=bool)
        return latent, times, mask

    if n == max_frames:
        return latent, times, np.ones(n, dtype=bool)

    if n < max_frames:
        out_latent = np.zeros((max_frames, MERT_DIM), dtype=np.float32)
        out_times = np.zeros(max_frames, dtype=np.float32)
        out_mask = np.zeros(max_frames, dtype=bool)
        out_latent[:n] = latent
        out_times[:n] = times
        out_mask[:n] = True
        return out_latent, out_times, out_mask

    return latent[:max_frames], times[:max_frames], np.ones(max_frames, dtype=bool)


def require_mert_deps() -> None:
    """Raise ImportError with install hint if MERT deps missing."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "MERT extraction requires PyTorch and Hugging Face transformers:\n"
            "  pip install torch transformers\n"
            "Then run warm_mert_cache.py to build workspace/cache/mert/*.npz"
        ) from exc
