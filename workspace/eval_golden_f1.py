#!/usr/bin/env python3
"""Onset F1: golden GT .tja vs exported pred .tja (same metric as training)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "workspace") not in sys.path:
    sys.path.insert(0, str(_ROOT / "workspace"))

from chart_parser import NoteType, parse_file  # noqa: E402
from train.metrics import onset_f1, unified_events_to_chart  # noqa: E402

GOLDEN = _ROOT / "workspace" / "train" / "outputs" / "m4" / "golden"

_TO_UNIFIED: dict[str, str] = {
    "don": "DON",
    "ka": "KA",
    "don_big": "DON_BIG",
    "ka_big": "KA_BIG",
    "roll_start": "ROLL_START",
    "roll_big_start": "ROLL_BIG_START",
    "balloon_start": "BALLOON_START",
    "balloon_big_start": "BALLOON_BIG_START",
    "roll_end": "ROLL_END",
    "don_2p": "DON_2P",
    "ka_2p": "KA_2P",
    "hidden": "HIDDEN",
    "unknown": "UNKNOWN",
}


def tja_onset_events(path: Path | str, course: str) -> list[dict]:
    result = parse_file(path)
    if result.song is None:
        return []
    for c in result.song.courses:
        if c.name != course:
            continue
        out: list[dict] = []
        for e in c.events:
            if e.note_type == NoteType.REST:
                continue
            out.append(
                {
                    "time": e.time_ms / 1000.0,
                    "type": _TO_UNIFIED.get(e.note_type.value, "UNKNOWN"),
                }
            )
        return out
    return []


def eval_pair(
    gt_path: Path,
    pred_path: Path,
    *,
    course: str,
    collapse: bool,
    type_aware: bool,
    tol_ms: float,
) -> dict:
    gt_events = unified_events_to_chart(
        tja_onset_events(gt_path, course), collapse=collapse
    )
    pred_events = unified_events_to_chart(
        tja_onset_events(pred_path, course), collapse=collapse
    )
    m = onset_f1(
        pred_events, gt_events, tol_ms=tol_ms, type_aware=type_aware
    )
    return {
        **m,
        "n_gt": len(gt_events),
        "n_pred": len(pred_events),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", default="Normal")
    ap.add_argument("--manifest", type=Path, default=GOLDEN / "manifest.json")
    ap.add_argument("--tol-ms", type=float, default=25.0)
    ap.add_argument("--no-collapse", action="store_true")
    ap.add_argument("--timing-only", action="store_true", help="ignore don/ka type")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    collapse = not args.no_collapse
    type_aware = not args.timing_only

    totals = {"tp": 0, "fp": 0, "fn": 0}
    rows: list[dict] = []

    mode = "collapsed don/ka" if collapse else "full types"
    if not type_aware:
        mode += ", timing-only"
    print(f"course={args.course} tol={args.tol_ms}ms {mode}\n")

    for entry in manifest:
        sid = entry["id"]
        gt_path = GOLDEN / Path(entry["gt_tja"]).name
        pred_path = GOLDEN / Path(entry["pred_tja"]).name
        m = eval_pair(
            gt_path,
            pred_path,
            course=args.course,
            collapse=collapse,
            type_aware=type_aware,
            tol_ms=args.tol_ms,
        )
        totals["tp"] += m["tp"]
        totals["fp"] += m["fp"]
        totals["fn"] += m["fn"]
        rows.append({"id": sid, **m})
        print(
            f"{sid}: F1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
            f"tp={m['tp']} fp={m['fp']} fn={m['fn']} "
            f"pred={m['n_pred']} gt={m['n_gt']}"
        )

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    macro = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    print(
        f"\nmacro F1={macro:.3f} P={prec:.3f} R={rec:.3f} "
        f"(tp={tp} fp={fp} fn={fn}, n={len(rows)} songs)"
    )

    out = GOLDEN / f"f1_report_{args.course.lower()}.json"
    out.write_text(
        json.dumps(
            {
                "course": args.course,
                "tol_ms": args.tol_ms,
                "collapse": collapse,
                "type_aware": type_aware,
                "macro_f1": macro,
                "precision": prec,
                "recall": rec,
                "totals": totals,
                "songs": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"-> {out}")


if __name__ == "__main__":
    main()
