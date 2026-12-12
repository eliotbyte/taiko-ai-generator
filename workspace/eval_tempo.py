#!/usr/bin/env python3
"""Evaluate tempo.estimate against TJA ground truth on constant-BPM songs (slotnet3 cache mel).

    python workspace/eval_tempo.py --limit 300      # → reports/tempo_eval.json

BPM correct: |est - gt| < 0.05 BPM, octave-insensitive variant also reported.
Phase correct: est beats within 15 ms of GT beats (GT first measure = -OFFSET).
Drift: worst |est beat - GT beat| over the song (ms) when BPM is right.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_WS = Path(__file__).resolve().parent
sys.path.insert(0, str(_WS))

from slotnet.data import CACHE_DIR, FPS, load_records, onset_curve, song_key  # noqa: E402
from tempo import estimate, low_band_onset  # noqa: E402
from train.grid import offset_pad  # noqa: E402


def one(rec: dict) -> dict | None:
    d = CACHE_DIR / song_key(rec)
    if not (d / "mel.npy").is_file():
        return None
    mel = np.load(d / "mel.npy").astype(np.float32)
    est = estimate(onset_curve(mel), FPS, low_band_onset(mel))
    pad = offset_pad(float(rec["offset"]))
    gt_bpm = float(rec["bpm"])
    gt_beat0 = -float(rec["offset"]) + pad  # first measure in padded-audio seconds
    period_gt = 60.0 / gt_bpm
    bpm_ok = abs(est["bpm"] - gt_bpm) < 0.05
    ratio = est["bpm"] / gt_bpm
    octave_ok = any(abs(ratio - r) < 0.0005 * r for r in (0.5, 1.0, 2.0, 2 / 3, 1.5))
    # phase / drift against GT beats (only meaningful when BPM matches)
    dur = len(mel) / FPS
    gt_beats = gt_beat0 + np.arange(int((dur - gt_beat0) / period_gt)) * period_gt
    gt_beats = gt_beats[gt_beats > 0]
    period_e = 60.0 / est["bpm"]
    k = np.round((gt_beats - est["beat0"]) / period_e)
    err = gt_beats - (est["beat0"] + k * period_e)
    phase_err = float(np.median(np.abs(err))) * 1000
    drift = float(np.abs(err).max()) * 1000
    db_ok = abs(((est["downbeat0"] - gt_beat0) / period_gt) % 4) < 0.1 or abs(((est["downbeat0"] - gt_beat0) / period_gt) % 4 - 4) < 0.1
    return {
        "id": rec["id"],
        "gt_bpm": gt_bpm,
        "est_bpm": round(est["bpm"], 3),
        "bpm_ok": bpm_ok,
        "octave_ok": octave_ok,
        "phase_med_ms": round(phase_err, 1),
        "drift_max_ms": round(drift, 1),
        "downbeat_ok": bool(db_ok),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()
    recs = [r for r in load_records() if not r["has_bpmchange"]]
    random.Random(0).shuffle(recs)
    recs = recs[: args.limit]
    with ProcessPoolExecutor(10) as ex:
        rows = [r for r in ex.map(one, recs, chunksize=4) if r]
    bpm_ok = np.array([r["bpm_ok"] for r in rows])
    good = [r for r in rows if r["bpm_ok"]]
    usable = [r for r in good if r["phase_med_ms"] < 15 and r["drift_max_ms"] < 40]
    summary = {
        "n": len(rows),
        "bpm_exact": float(bpm_ok.mean()),
        "bpm_octave_or_exact": float(np.mean([r["octave_ok"] for r in rows])),
        "phase_ok_given_bpm": float(np.mean([r["phase_med_ms"] < 15 for r in good])) if good else 0,
        "usable_grid": len(usable) / len(rows),
        "downbeat_ok_given_usable": float(np.mean([r["downbeat_ok"] for r in usable])) if usable else 0,
    }
    out = _WS.parent / "reports" / "tempo_eval.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
