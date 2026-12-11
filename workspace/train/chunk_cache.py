"""Per-song chunk cache — skip re-reading audio + mel on every train run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .context import GENRE_PATH, SECTION_PATH

if TYPE_CHECKING:
    from .dataset import ChunkSample

_ROOT = Path(__file__).resolve().parents[2]
UNIFIED_PATH = _ROOT / "workspace" / "data" / "unified.jsonl"
CACHE_DIR = _ROOT / "workspace" / "cache" / "chunks"
CACHE_VERSION = 1


def _safe_song_id(song_id: str) -> str:
    return song_id.replace("/", "__").replace("\\", "__").replace(":", "_")


def cache_path(song_id: str, stages: tuple[str, ...], mel_frames: int) -> Path:
    stages_key = "_".join(stages)
    return CACHE_DIR / f"{_safe_song_id(song_id)}__{stages_key}__m{mel_frames}.npz"


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.is_file() else 0.0


def source_fingerprint(
    rec: dict,
    root: Path,
    *,
    stages: tuple[str, ...],
    mel_frames: int,
) -> dict[str, object]:
    audio = root / rec["audio_path"].replace("\\", "/")
    tja = root / rec["tja_path"].replace("\\", "/")
    return {
        "v": CACHE_VERSION,
        "stages": list(stages),
        "mel_frames": mel_frames,
        "audio_mtime": _mtime(audio),
        "tja_mtime": _mtime(tja),
        "unified_mtime": _mtime(UNIFIED_PATH),
        "genre_mtime": _mtime(GENRE_PATH),
        "section_mtime": _mtime(SECTION_PATH),
    }


def fingerprint_matches(cached: dict[str, object], current: dict[str, object]) -> bool:
    return all(cached.get(k) == current.get(k) for k in current)


def samples_to_arrays(samples: list) -> dict[str, np.ndarray | int]:
    n = len(samples)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "chunk_idx": np.array([s.chunk_idx for s in samples], dtype=np.int32),
        "chart_beat_start": np.array(
            [s.chart_beat_start for s in samples], dtype=np.int32
        ),
        "chart_times": np.stack([s.chart_times for s in samples]),
        "mel": np.stack([s.mel for s in samples]),
        "slot_mel": np.stack([s.slot_mel for s in samples]),
        "slot_onset": np.stack([s.slot_onset for s in samples]),
        "slot_beat_idx": np.stack([s.slot_beat_idx for s in samples]),
        "position_frac": np.array([s.position_frac for s in samples], dtype=np.float32),
        "style_vec": np.stack([s.style_vec for s in samples]),
        "section_id": np.array([s.section_id for s in samples], dtype=np.int32),
        "stage": np.array([s.stage for s in samples], dtype=np.int32),
        "condition_mask": np.stack([s.condition_mask for s in samples]),
        "condition_types": np.stack([s.condition_types for s in samples]),
        "note_labels": np.stack([s.note_labels for s in samples]),
        "gogo_labels": np.stack([s.gogo_labels for s in samples]),
        "scroll_labels": np.stack([s.scroll_labels for s in samples]),
    }


def arrays_to_samples(arrays: dict[str, np.ndarray | int], song_id: str) -> list:
    from .dataset import ChunkSample

    n = int(arrays["n"])
    if n == 0:
        return []
    out: list[ChunkSample] = []
    for i in range(n):
        out.append(
            ChunkSample(
                song_id=song_id,
                chunk_idx=int(arrays["chunk_idx"][i]),
                chart_beat_start=int(arrays["chart_beat_start"][i]),
                chart_times=arrays["chart_times"][i],
                mel=arrays["mel"][i],
                slot_mel=arrays["slot_mel"][i],
                slot_onset=arrays["slot_onset"][i],
                slot_beat_idx=arrays["slot_beat_idx"][i],
                position_frac=float(arrays["position_frac"][i]),
                style_vec=arrays["style_vec"][i],
                section_id=int(arrays["section_id"][i]),
                stage=int(arrays["stage"][i]),
                condition_mask=arrays["condition_mask"][i],
                condition_types=arrays["condition_types"][i],
                note_labels=arrays["note_labels"][i],
                gogo_labels=arrays["gogo_labels"][i],
                scroll_labels=arrays["scroll_labels"][i],
            )
        )
    return out


def load_cached(
    song_id: str,
    rec: dict,
    root: Path,
    *,
    stages: tuple[str, ...],
    mel_frames: int,
) -> list | None:
    path = cache_path(song_id, stages, mel_frames)
    if not path.is_file():
        return None
    fp = source_fingerprint(rec, root, stages=stages, mel_frames=mel_frames)
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if not fingerprint_matches(meta, fp):
                return None
            return arrays_to_samples(dict(z), song_id)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def save_cached(
    song_id: str,
    rec: dict,
    root: Path,
    samples: list,
    *,
    stages: tuple[str, ...],
    mel_frames: int,
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = cache_path(song_id, stages, mel_frames)
    fp = source_fingerprint(rec, root, stages=stages, mel_frames=mel_frames)
    payload = samples_to_arrays(samples)
    meta = {**fp, "mmap": True}
    payload["meta"] = np.array(json.dumps(meta))
    np.savez(path, **payload)


def needs_mmap_repack(path: Path) -> bool:
    if not path.is_file():
        return True
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            return not meta.get("mmap")
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return True


def cached_chunk_count(path: Path) -> int:
    with np.load(path, allow_pickle=False) as z:
        return int(z["n"])


def accumulate_label_counts(path: Path, counts: np.ndarray) -> None:
    with np.load(path, mmap_mode="r", allow_pickle=False) as z:
        labels = z["note_labels"]
        for row in labels:
            for lbl in row:
                counts[int(lbl)] += 1.0

