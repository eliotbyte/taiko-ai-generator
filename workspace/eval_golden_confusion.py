#!/usr/bin/env python3
"""Per-class slot confusion on golden holdout (full inference vs GT grid)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from chart_parser import bpm_timeline_from_file  # noqa: E402
from inference.pipeline import ChartInference  # noqa: E402
from train.constants import NOTE_CLASSES, N_NOTE_CLASSES  # noqa: E402
from train.grid import build_snap_grid  # noqa: E402
from train.songs import load_golden_ids  # noqa: E402

UNIFIED = _WS / "data" / "unified.jsonl"
DEFAULT_CKPT = _WS / "train" / "outputs" / "m3" / "m3_cascade.pt"
OUT = _WS / "train" / "outputs" / "m4" / "golden" / "confusion_normal.json"


def _load_unified() -> dict[str, dict]:
    out: dict[str, dict] = {}
    with UNIFIED.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


def _align_by_time(
    gt_slots: list,
    pred_slots: list,
    *,
    tol: float = 0.02,
) -> list[tuple[int, int]]:
    pred_map: dict[float, int] = {}
    for i, s in enumerate(pred_slots):
        pred_map[round(s.chart_time, 3)] = s.note_idx
    pairs: list[tuple[int, int]] = []
    for g in gt_slots:
        key = round(g.chart_time, 3)
        pi = pred_map.get(key)
        if pi is None:
            for dk, dv in pred_map.items():
                if abs(dk - key) <= tol:
                    pi = dv
                    break
        if pi is not None:
            pairs.append((g.note_idx, pi))
    return pairs


def eval_confusion(
    infer: ChartInference,
    *,
    difficulty: str = "Normal",
    golden_ids: list[str] | None = None,
    unified: dict[str, dict] | None = None,
) -> dict:
    unified = unified or _load_unified()
    golden_ids = sorted(golden_ids or load_golden_ids())
    matrix = np.zeros((N_NOTE_CLASSES, N_NOTE_CLASSES), dtype=np.int64)
    per_song: dict[str, dict] = {}

    for sid in golden_ids:
        rec = unified.get(sid)
        if rec is None:
            continue
        audio = _ROOT / rec["audio_path"].replace("\\", "/")
        gt_tja = _ROOT / rec["tja_path"].replace("\\", "/")
        if not audio.is_file():
            continue

        result = infer.run(
            audio,
            offset_sec=float(rec["offset"]),
            gt_tja=gt_tja,
        )
        pred_slots = result.stage_slots.get(difficulty, [])
        segments = bpm_timeline_from_file(gt_tja)
        gt_slots = build_snap_grid(
            rec["difficulties"][difficulty]["events"],
            segments,
            offset_sec=float(rec["offset"]),
            duration_sec=result.duration_chart_sec,
        )
        pairs = _align_by_time(gt_slots, pred_slots)
        song_mat = np.zeros((N_NOTE_CLASSES, N_NOTE_CLASSES), dtype=np.int64)
        for gi, pi in pairs:
            matrix[gi, pi] += 1
            song_mat[gi, pi] += 1

        gt_counts = song_mat.sum(axis=1)
        pred_counts = song_mat.sum(axis=0)
        rest_gt = int(gt_counts[0])
        rest_pred = int(pred_counts[0])
        sustain_pred = int(
            pred_counts[5] + pred_counts[6] + pred_counts[7] + pred_counts[9]
        )
        per_song[sid] = {
            "n_aligned": len(pairs),
            "n_gt_slots": len(gt_slots),
            "n_pred_slots": len(pred_slots),
            "gt_rest_pct": 100.0 * rest_gt / max(len(pairs), 1),
            "pred_rest_pct": 100.0 * rest_pred / max(len(pairs), 1),
            "pred_sustain_pct": 100.0 * sustain_pred / max(len(pairs), 1),
        }

    row_sums = matrix.sum(axis=1, keepdims=True)
    row_acc = np.divide(
        np.diag(matrix),
        row_sums.squeeze(),
        where=row_sums.squeeze() > 0,
        out=np.zeros(N_NOTE_CLASSES),
    )

    col_sums = matrix.sum(axis=0)
    pred_share = col_sums / max(col_sums.sum(), 1)

    summary: dict[str, dict] = {}
    for i, name in enumerate(NOTE_CLASSES):
        summary[name] = {
            "gt_count": int(row_sums[i, 0]),
            "pred_count": int(col_sums[i]),
            "pred_share_pct": round(100.0 * pred_share[i], 2),
            "recall": round(float(row_acc[i]), 4),
        }

    return {
        "difficulty": difficulty,
        "n_songs": len(per_song),
        "n_pairs": int(matrix.sum()),
        "matrix": matrix.tolist(),
        "class_names": list(NOTE_CLASSES),
        "per_class": summary,
        "per_song": per_song,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--difficulty", default="Normal")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    infer = ChartInference(args.ckpt, device=args.device)
    report = eval_confusion(infer, difficulty=args.difficulty)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out} pairs={report['n_pairs']}")
    for name in ("REST", "DON", "KA", "ROLL_START", "BALLOON_START"):
        s = report["per_class"][name]
        print(
            f"  {name:16s} gt={s['gt_count']:6d} "
            f"pred={s['pred_count']:6d} ({s['pred_share_pct']:5.1f}%) "
            f"recall={s['recall']:.3f}"
        )


if __name__ == "__main__":
    main()
