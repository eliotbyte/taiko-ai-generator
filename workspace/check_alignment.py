#!/usr/bin/env python3
"""Data gate: do chart notes land on audio onsets?

Runs the same path the training data uses (`build_snap_grid` + `load_padded_audio`)
and measures the z-scored onset strength at note slots. Aligned charts score ~1.3+,
a shifted chart scores ~0.4 (rhythm periodicity alone).

    python workspace/check_alignment.py --sample 100
    python workspace/check_alignment.py --all          # slow, writes per-song list

Output: reports/alignment_check.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import librosa
import numpy as np

_WS = Path(__file__).resolve().parent
_ROOT = _WS.parent
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from chart_parser import BpmSegment  # noqa: E402
from train.constants import NOTE_TO_IDX  # noqa: E402
from train.features import load_padded_audio  # noqa: E402
from train.grid import build_snap_grid, load_bpm_timeline  # noqa: E402

UNIFIED = _WS / "data" / "unified.jsonl"
HOP = 256
# local search window: absorbs onset-detector latency, not a real misalignment
JITTER_SEC = 0.04
HIT_CLASSES = {NOTE_TO_IDX[k] for k in ("DON", "KA", "DON_BIG", "KA_BIG")}

Z_GOOD = 1.0  # per-song threshold
MIN_GOOD_FRAC = 0.85  # gate: share of songs above Z_GOOD


def load_records(path: Path = UNIFIED) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def note_padded_times(rec: dict, course: str = "Normal") -> np.ndarray:
    segs = load_bpm_timeline(_ROOT / rec["tja_path"])
    if not segs:
        segs = [BpmSegment(start_sec=-float(rec["offset"]), bpm=float(rec["bpm"]))]
    grid = build_snap_grid(
        rec["difficulties"][course]["events"],
        segs,
        offset_sec=float(rec["offset"]),
        duration_sec=float(rec["duration_sec"]),
    )
    return np.array([s.padded_time for s in grid if s.note_idx in HIT_CLASSES])


def alignment_z(rec: dict, course: str = "Normal") -> tuple[float, float]:
    """Return (z, best_jitter_sec): mean z-scored onset strength at note times."""
    times = note_padded_times(rec, course)
    if len(times) < 20:
        return float("nan"), 0.0
    y, sr = load_padded_audio(_ROOT / rec["audio_path"], float(rec["offset"]))
    o = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    o = (o - o.mean()) / (o.std() + 1e-6)
    best, best_d = -np.inf, 0.0
    for d in np.arange(-JITTER_SEC, JITTER_SEC + 1e-9, 0.01):
        fr = np.round((times + d) * sr / HOP).astype(int)
        fr = fr[(fr >= 0) & (fr < len(o))]
        if len(fr) == 0:
            continue
        v = float(o[fr].mean())
        if v > best:
            best, best_d = v, float(d)
    return best, best_d


def run(records: list[dict], course: str = "Normal") -> dict:
    rows = []
    for i, rec in enumerate(records, 1):
        if course not in rec["difficulties"]:
            continue
        try:
            z, d = alignment_z(rec, course)
        except Exception as e:  # noqa: BLE001 — report, don't stop the sweep
            rows.append({"id": rec["id"], "error": repr(e)})
            continue
        rows.append({"id": rec["id"], "offset": rec["offset"], "z": round(z, 3), "jitter": d})
        if i % 25 == 0:
            print(f"  {i}/{len(records)}", flush=True)
    zs = np.array([r["z"] for r in rows if "z" in r and np.isfinite(r["z"])])
    good_frac = float(np.mean(zs >= Z_GOOD)) if len(zs) else 0.0
    return {
        "course": course,
        "n": len(zs),
        "z_mean": float(zs.mean()) if len(zs) else None,
        "z_median": float(np.median(zs)) if len(zs) else None,
        "good_frac": good_frac,
        "gate": {"z_good": Z_GOOD, "min_good_frac": MIN_GOOD_FRAC, "passed": good_frac >= MIN_GOOD_FRAC},
        "bad": sorted((r for r in rows if r.get("z", 0) < Z_GOOD or "error" in r), key=lambda r: r.get("z", -9)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--course", default="Normal")
    ap.add_argument("--out", type=Path, default=_ROOT / "reports" / "alignment_check.json")
    args = ap.parse_args()

    recs = load_records()
    if not args.all:
        recs = random.Random(args.seed).sample(recs, min(args.sample, len(recs)))
    res = run(recs, args.course)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"n={res['n']} z_mean={res['z_mean']:.2f} z_median={res['z_median']:.2f} "
        f"good(z>={Z_GOOD})={res['good_frac']:.0%} gate={'PASS' if res['gate']['passed'] else 'FAIL'}"
    )
    print(f"bad songs: {len(res['bad'])} → {args.out}")


if __name__ == "__main__":
    main()
