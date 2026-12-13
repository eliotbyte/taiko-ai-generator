#!/usr/bin/env python3
"""Build the slotnet cache: per song mel.npy (float16, mmap-able) + grid.npz, and index.json.

    python workspace/slotnet/cache.py --workers 12
    python workspace/slotnet/cache.py --limit 20          # quick

grid.npz holds, per course C present: C_frames, C_labels, C_pos (0..11 in beat),
C_beat (beat in bar), C_bpm, C_gogo. Each index row carries the alignment z (onset strength
at hit frames, all courses) and per course: note counts, off-grid / lost notes and whether
the TJA round trip is exact. dataset.select()/course_ok() use them to exclude bad data.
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
    FPS,
    HIT_LABELS,
    IGNORE,
    alignment_z,
    course_charts,
    holdout_ids,
    load_audio,
    load_records,
    log_mel,
    onset_curve,
    song_key,
)
from tickchart import roundtrip_errors  # noqa: E402

CACHE_VERSION = 4  # 4: Edit (Ura) course; mel.npy of v3 reused


def build_one(rec: dict, out_dir: Path, force: bool = False) -> dict:
    key = song_key(rec)
    d = out_dir / key
    meta_path = d / "meta.json"
    if not force and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("v") == CACHE_VERSION:
            return meta
    charts = course_charts(rec)
    if not force and (d / "mel.npy").is_file():  # the mel does not depend on the chart
        from train.grid import offset_pad

        mel = np.load(d / "mel.npy").astype(np.float32)
        pad = offset_pad(float(rec["offset"]))
    else:
        y, pad = load_audio(rec)
        mel = log_mel(y)

    arrays: dict[str, np.ndarray] = {}
    courses: dict[str, dict] = {}
    hit_frames = []
    for name, tc in charts.items():
        frames = np.round((tc.times_ms / 1000.0 + pad) * FPS).astype(np.int64)
        in_audio = (frames >= 0) & (frames < len(mel))
        labels = tc.labels.copy()
        labels[~in_audio] = IGNORE
        hit_frames.append(frames[np.isin(labels, HIT_LABELS)])
        arrays |= {
            f"{name}_frames": np.clip(frames, 0, len(mel) - 1).astype(np.int32),
            f"{name}_labels": labels.astype(np.int8),
            f"{name}_pos": tc.pos_in_beat,
            f"{name}_beat": tc.beat,
            f"{name}_bpm": tc.bpm.astype(np.float32),
            f"{name}_gogo": tc.gogo,
        }
        courses[name] = {
            "notes": tc.n_notes,
            "level": tc.level,
            "offgrid": tc.offgrid,
            "lost": tc.lost,
            "ticks": int(len(labels)),
            "outside_audio": int((~in_audio & (tc.labels > 0)).sum()),
            "roundtrip_ok": not roundtrip_errors(tc),
        }
    z = alignment_z(onset_curve(mel), np.concatenate(hit_frames)) if hit_frames else float("nan")
    if meta_path.is_file():  # keep the v3 gate value: same mel, same split of good/bad songs
        old = json.loads(meta_path.read_text(encoding="utf-8")).get("z")
        z = float("nan") if old is None else old

    d.mkdir(parents=True, exist_ok=True)
    if not (d / "mel.npy").is_file() or force:
        np.save(d / "mel.npy", mel.astype(np.float16))
    np.savez(d / "grid.npz", **arrays)
    meta = {
        "v": CACHE_VERSION,
        "id": rec["id"],
        "tja": rec["tja_path"],
        "key": key,
        "split": rec.get("split"),
        "n_frames": int(len(mel)),
        "z": None if not np.isfinite(z) else round(float(z), 3),
        "courses": courses,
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
        futs = {ex.submit(build_one, r, args.out, args.force): r["tja_path"] for r in recs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                m = fut.result()
                m["holdout"] = m["id"] in hold
                m["golden"] = m["id"] in golden
                rows.append(m)
            except Exception as e:  # noqa: BLE001
                errors.append({"tja": futs[fut], "error": repr(e)})
            if i % 200 == 0:
                print(f"  {i}/{len(recs)}  {time.time() - t0:.0f}s", flush=True)

    rows.sort(key=lambda r: r["tja"])
    (args.out / "index.json").write_text(
        json.dumps({"rows": rows, "errors": errors}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    zs = np.array([r["z"] for r in rows if r["z"] is not None])
    n_c = sum(len(r["courses"]) for r in rows)
    rt_bad = sum(1 for r in rows for c in r["courses"].values() if not c["roundtrip_ok"])
    print(f"done {len(rows)} songs / {n_c} courses, {len(errors)} errors, {time.time() - t0:.0f}s")
    print(f"z mean={zs.mean():.2f} median={np.median(zs):.2f}; courses failing round trip: {rt_bad}")


if __name__ == "__main__":
    main()
