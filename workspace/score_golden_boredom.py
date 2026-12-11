#!/usr/bin/env python3
"""Benchmark boredom: golden GT vs model preds (m4/v05/v07/v08)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.chart_boredom import (  # noqa: E402
    boredom_from_slots,
    default_normalization_anchors,
)
from train.grid import build_native_grid  # noqa: E402
from train.songs import load_golden_ids  # noqa: E402

GOLDEN_ROOTS = {
    "gt": None,
    "m4": _ROOT / "workspace" / "train" / "outputs" / "m4" / "golden",
    "v05": _ROOT / "workspace" / "train" / "outputs" / "v05" / "golden",
    "v07": _ROOT / "workspace" / "train" / "outputs" / "v07" / "golden",
    "v08": _ROOT / "workspace" / "train" / "outputs" / "v08" / "golden",
}
REPORT_PATH = _ROOT / "reports" / "golden_boredom_benchmark.json"
COURSE = "Normal"


def _safe_name(song_id: str) -> str:
    return song_id.replace("/", "__").replace("\\", "__")


def _score_tja(path: Path, *, low: float, high: float) -> dict | None:
    if not path.is_file():
        return None
    try:
        slots = build_native_grid(path, course=COURSE)
    except (ValueError, OSError):
        return None
    if not slots:
        return None
    return boredom_from_slots(slots, norm_low=low, norm_high=high)


def main() -> None:
    norm = default_normalization_anchors()
    low = norm["low_raw"]
    high = norm["high_raw"]

    golden_ids = sorted(load_golden_ids())
    results: dict[str, dict] = {}
    summary: dict[str, dict] = {}

    for model, root in GOLDEN_ROOTS.items():
        per_song: dict[str, dict] = {}
        for sid in golden_ids:
            slug = _safe_name(sid)
            if model == "gt":
                path = GOLDEN_ROOTS["v08"] / f"{slug}_gt.tja"
                if not path.is_file():
                    for r in GOLDEN_ROOTS.values():
                        if r is not None:
                            alt = r / f"{slug}_gt.tja"
                            if alt.is_file():
                                path = alt
                                break
            else:
                if root is None:
                    continue
                path = root / f"{slug}_pred.tja"
            scored = _score_tja(path, low=low, high=high)
            if scored is not None:
                per_song[sid] = scored

        if not per_song:
            continue
        scores = [v["boredom_score"] for v in per_song.values()]
        kas = [v["ka_ratio"] for v in per_song.values()]
        summary[model] = {
            "n_songs": len(per_song),
            "mean_boredom": sum(scores) / len(scores),
            "mean_ka_ratio": sum(kas) / len(kas),
        }
        results[model] = per_song

        print(f"\n{model}: mean_boredom={summary[model]['mean_boredom']:.3f} ka={summary[model]['mean_ka_ratio']:.2f}")
        for sid in golden_ids:
            if sid not in per_song:
                continue
            s = per_song[sid]
            title = sid.split("/")[-1][:28]
            print(
                f"  {title:28s} boredom={s['boredom_score']:.3f} "
                f"ka={s['ka_ratio']:.2f} top={s['top_bar_pct']:.0%}"
            )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(
            {
                "course": COURSE,
                "normalization": {"low_raw": low, "high_raw": high, "anchors": norm["anchors"]},
                "summary": summary,
                "per_song": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
