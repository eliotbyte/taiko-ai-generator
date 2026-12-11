#!/usr/bin/env python3
"""Report roll/balloon % for golden GT vs pred (manifest or re-scan)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "workspace") not in sys.path:
    sys.path.insert(0, str(_ROOT / "workspace"))

from inference.chart_composition import (  # noqa: E402
    compare_composition,
    composition_from_tja,
    format_compare_line,
)

GOLDEN = _ROOT / "workspace" / "train" / "outputs" / "m4" / "golden"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", default="Normal")
    ap.add_argument("--manifest", type=Path, default=GOLDEN / "manifest.json")
    ap.add_argument("--scan", action="store_true", help="re-parse tja files on disk")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows: list[dict] = []
    n_bad = 0

    print(f"course={args.course}\n")
    for entry in manifest:
        sid = entry["id"]
        if args.scan or "composition" not in entry:
            gt_path = GOLDEN / Path(entry["gt_tja"]).name
            pred_path = GOLDEN / Path(entry["pred_tja"]).name
            gt = composition_from_tja(gt_path, args.course)
            pred_raw = composition_from_tja(pred_path, args.course)
            pred_exported = pred_raw
            cmp = compare_composition(
                gt, pred_raw, course=args.course, pred_exported=pred_exported
            )
        else:
            comp = entry["composition"][args.course]
            cmp = compare_composition(
                gt=_stats_from_dict(comp["gt"]),
                pred_raw=_stats_from_dict(comp["pred_raw"]),
                course=args.course,
                pred_exported=_stats_from_dict(comp["pred_exported"])
                if comp.get("pred_exported")
                else None,
            )

        if not cmp.generation_ok:
            n_bad += 1
        print(f"{sid}: {format_compare_line(cmp)}")
        rows.append({"id": sid, **cmp.to_dict()})

    out = GOLDEN / f"composition_report_{args.course.lower()}.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{bad_summary(n_bad, len(rows))} -> {out}")


def _stats_from_dict(d: dict):
    from inference.chart_composition import CompositionStats

    return CompositionStats(**d)


def bad_summary(n_bad: int, n_total: int) -> str:
    return f"{n_bad}/{n_total} songs flagged BAD (raw roll/balloon drift)"


if __name__ == "__main__":
    main()
