#!/usr/bin/env python3
"""Score per-song chart boredom (Normal GT from mmap cache)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.chart_boredom import (  # noqa: E402
    normalize_boredom,
    resolve_normalization_bounds,
    slot_boredom_features,
    synthetic_anchor_features,
)
from train.constants import SLOTS_PER_CHUNK, STAGE_TO_IDX  # noqa: E402
from train.dataset import ChartChunkDataset  # noqa: E402
from train.songs import load_golden_ids, select_m3_songs  # noqa: E402


def _song_labels_from_cache(z: np.lib.npyio.NpzFile) -> np.ndarray | None:
    labels = np.asarray(z["note_labels"], dtype=np.int64)
    if labels.ndim != 2 or labels.shape[1] != SLOTS_PER_CHUNK:
        return None
    chunk_idx = np.asarray(z["chunk_idx"], dtype=np.int64)
    order = np.argsort(chunk_idx, kind="stable")
    return labels[order].reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score per-song chart boredom (DON/KA only).")
    ap.add_argument("--difficulty", default="Normal")
    ap.add_argument("--storage", choices=("mmap", "ram"), default="mmap")
    ap.add_argument("--out-dir", type=Path, default=_ROOT / "workspace" / "train" / "outputs" / "v05")
    args = ap.parse_args()

    course = str(args.difficulty)
    if course not in STAGE_TO_IDX:
        raise SystemExit(f"unknown course {course!r}; expected one of {list(STAGE_TO_IDX.keys())}")

    norm = synthetic_anchor_features()
    high_raw = float(norm["don_every_slot"]["raw_boredom"])

    t0 = time.time()
    ids = sorted(
        set(select_m3_songs(split="train"))
        | set(select_m3_songs(split="val"))
        | set(load_golden_ids())
    )

    ds = ChartChunkDataset(ids, stages=(course,), storage=args.storage)  # type: ignore[arg-type]
    if ds.storage != "mmap":
        raise SystemExit("score script expects storage=mmap for speed; pass --storage mmap")

    by_song_path: dict[str, Path] = {}
    for ref in ds.refs:
        by_song_path[ref.song_id] = ref.cache_path

    out_songs: dict[str, dict] = {}
    raw_vals: list[float] = []

    for sid, path in by_song_path.items():
        try:
            with np.load(path, mmap_mode="r", allow_pickle=False) as z:
                flat = _song_labels_from_cache(z)
        except OSError:
            flat = None
        if flat is None or flat.size == 0:
            continue
        feat = slot_boredom_features(flat)
        out_songs[sid] = {
            "song_id": sid,
            "course": course,
            "raw_boredom": feat.raw_boredom,
            "features": feat.to_dict(),
        }
        raw_vals.append(feat.raw_boredom)

    if not out_songs:
        raise SystemExit("no songs scored (empty feature list)")

    low_raw = float(np.percentile(np.array(raw_vals, dtype=np.float64), 5))
    score_vals: list[float] = []
    for row in out_songs.values():
        raw = row["raw_boredom"]
        score = normalize_boredom(raw, low_raw=low_raw, high_raw=high_raw)
        row["boredom_score"] = score
        row["features"]["boredom_score"] = score
        score_vals.append(score)

    if not out_songs:
        raise SystemExit("no songs scored (empty feature list)")

    raw_arr = np.array(raw_vals, dtype=np.float64)
    score_arr = np.array(score_vals, dtype=np.float64)

    report = {
        "course": course,
        "n_songs": len(out_songs),
        "normalization": {
            "low_raw": low_raw,
            "high_raw": high_raw,
            "low_source": "corpus_p05",
            "high_source": "don_every_slot",
            "anchors": norm,
        },
        "corpus_raw_p05": float(np.percentile(raw_arr, 5)),
        "corpus_raw_p50": float(np.percentile(raw_arr, 50)),
        "corpus_raw_p95": float(np.percentile(raw_arr, 95)),
        "corpus_score_p05": float(np.percentile(score_arr, 5)),
        "corpus_score_p50": float(np.percentile(score_arr, 50)),
        "corpus_score_p95": float(np.percentile(score_arr, 95)),
        "songs": out_songs,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"boredom_{course.lower()}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"wrote {out_path} songs={len(out_songs)} "
        f"score_p50={report['corpus_score_p50']:.3f} in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
