#!/usr/bin/env python3
"""Build the slotnet cache: per song mel.npy (float16, mmap-able) + grid.npz, and index.json.

    python workspace/slotnet/cache.py --workers 12
    python workspace/slotnet/cache.py --limit 20          # quick

Each index row carries the alignment z (onset strength at note frames, all courses) and
per-course lost-note share; `select()` in dataset.py uses them to exclude bad songs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import (  # noqa: E402
    CACHE_DIR,
    COURSES,
    FPS,
    alignment_z,
    holdout_ids,
    load_audio,
    load_records,
    log_mel,
    onset_curve,
    song_grid,
    song_key,
)

CACHE_VERSION = 1


def build_one(rec: dict, out_dir: Path, force: bool = False) -> dict:
    key = song_key(rec["id"])
    d = out_dir / key
    meta_path = d / "meta.json"
    if not force and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("v") == CACHE_VERSION:
            return meta
    g = song_grid(rec)
    y, pad = load_audio(rec)
    mel = log_mel(y)
    frames = np.round((g.times + pad) * FPS).astype(np.int64)
    in_audio = (frames >= 0) & (frames < len(mel))
    g.labels[:, ~in_audio] = -1  # notes past the audio end can't be learned
    hit = (g.labels > 0).any(axis=0) & in_audio
    z = alignment_z(onset_curve(mel), frames[hit])

    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "mel.npy", mel.astype(np.float16))
    np.savez(
        d / "grid.npz",
        frames=np.clip(frames, 0, len(mel) - 1).astype(np.int32),
        times=g.times,
        subdiv=g.subdiv,
        beat=g.beat,
        bpm=g.bpm,
        labels=g.labels,
        big=g.big,
    )
    meta = {
        "v": CACHE_VERSION,
        "id": rec["id"],
        "key": key,
        "split": rec.get("split"),
        "n_frames": int(len(mel)),
        "n_slots": int(len(g.times)),
        "z": None if not np.isfinite(z) else round(float(z), 3),
        "lost": {c: (None if not np.isfinite(v) else round(float(v), 4)) for c, v in zip(COURSES, g.lost_frac)},
        "has": {c: bool((g.labels[i] > 0).any()) for i, c in enumerate(COURSES)},
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=CACHE_DIR)
    args = ap.parse_args()

    recs = load_records()
    if args.limit:
        recs = recs[: args.limit]
    hold, golden = holdout_ids()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, errors = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_one, r, args.out, args.force): r["id"] for r in recs}
        for i, fut in enumerate(as_completed(futs), 1):
            sid = futs[fut]
            try:
                m = fut.result()
                m["holdout"] = sid in hold
                m["golden"] = sid in golden
                rows.append(m)
            except Exception as e:  # noqa: BLE001
                errors.append({"id": sid, "error": repr(e)})
            if i % 100 == 0:
                print(f"  {i}/{len(recs)}  {time.time() - t0:.0f}s", flush=True)

    rows.sort(key=lambda r: r["id"])
    (args.out / "index.json").write_text(
        json.dumps({"rows": rows, "errors": errors}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    zs = np.array([r["z"] for r in rows if r["z"] is not None])
    print(f"done {len(rows)} songs, {len(errors)} errors, {time.time() - t0:.0f}s")
    if len(zs):
        print(f"z mean={zs.mean():.2f} median={np.median(zs):.2f} z<1: {(zs < 1).sum()}")


if __name__ == "__main__":
    main()
