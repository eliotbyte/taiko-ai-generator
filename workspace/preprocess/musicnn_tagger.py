"""MusiCNN (Essentia) auto-tagging — same family as Essentia.js browser RT demos."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "workspace" / "models" / "musicnn"
MODEL_PB_URL = "https://essentia.upf.edu/models/autotagging/msd/msd-musicnn-1.pb"
MODEL_JSON_URL = "https://essentia.upf.edu/models/autotagging/msd/msd-musicnn-1.json"

SAMPLE_RATE = 16000
# MusiCNN: 3s patches, ~1s hop in offline TensorflowPredictMusiCNN
FRAME_HOP_SEC = 1.0

_predictor = None
_labels: list[str] | None = None


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1000:
        return
    print(f"Downloading {dest.name}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "taiko-genre/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def ensure_assets() -> tuple[Path, Path]:
    pb = MODELS_DIR / "msd-musicnn-1.pb"
    meta = MODELS_DIR / "msd-musicnn-1.json"
    _download(MODEL_PB_URL, pb)
    _download(MODEL_JSON_URL, meta)
    return pb, meta


def load_labels() -> list[str]:
    global _labels
    if _labels is not None:
        return _labels
    _, meta_path = ensure_assets()
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    _labels = list(data["classes"])
    return _labels


def _get_predictor():
    global _predictor
    if _predictor is not None:
        return _predictor
    from essentia.standard import TensorflowPredictMusiCNN

    pb, _ = ensure_assets()
    _predictor = TensorflowPredictMusiCNN(graphFilename=str(pb))
    return _predictor


def framewise_tagging(audio_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Run MSD MusiCNN on full track.
    Returns (scores [T, 50], frame_center_times [T]).
    """
    from essentia.standard import MonoLoader

    path = Path(audio_path)
    audio = MonoLoader(filename=str(path), sampleRate=SAMPLE_RATE, resampleQuality=4)()
    scores = np.asarray(_get_predictor()(audio), dtype=np.float32)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)

    # Each row ~1s hop, centered on patch grid
    n = scores.shape[0]
    times = (np.arange(n, dtype=np.float64) + 0.5) * FRAME_HOP_SEC
    return scores, times


def top_tags_in_window(
    frame_scores: np.ndarray,
    frame_times: np.ndarray,
    t_start: float,
    t_end: float,
    *,
    top_k: int = 3,
) -> list[dict[str, float | str]]:
    labels = load_labels()
    mask = (frame_times >= t_start) & (frame_times < t_end)
    if not np.any(mask):
        return []

    pooled = frame_scores[mask].mean(axis=0)
    order = np.argsort(pooled)[::-1][:top_k]
    out: list[dict[str, float | str]] = []
    for j in order:
        if pooled[j] < 0.01:
            continue
        out.append({"label": labels[int(j)], "score": round(float(pooled[j]), 4)})
    return out


def top32_vector_in_window(
    frame_scores: np.ndarray,
    frame_times: np.ndarray,
    t_start: float,
    t_end: float,
) -> list[dict[str, float | str]]:
    labels = load_labels()
    mask = (frame_times >= t_start) & (frame_times < t_end)
    if not np.any(mask):
        return []
    pooled = frame_scores[mask].mean(axis=0)
    order = np.argsort(pooled)[::-1][:32]
    return [
        {"label": labels[int(j)], "score": round(float(pooled[j]), 4)}
        for j in order
        if pooled[j] >= 0.01
    ]
