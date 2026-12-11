#!/usr/bin/env python3
"""M4: audio → cascade chart → .tja export."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "workspace") not in sys.path:
    sys.path.insert(0, str(_ROOT / "workspace"))

from inference.chart_composition import (  # noqa: E402
    compare_composition,
    composition_from_slots,
    composition_from_tja,
    format_compare_line,
)
from inference.pipeline import DEFAULT_CKPT, ChartInference  # noqa: E402


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description="M4 chart inference → .tja")
    ap.add_argument("--audio", type=Path, required=True, help="input .ogg/.wav")
    ap.add_argument("--out", type=Path, required=True, help="output .tja path")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--title", default=None)
    ap.add_argument("--wave", default=None, help="WAVE filename in tja (default: audio basename)")
    ap.add_argument("--offset", type=float, default=None, help="manual OFFSET override")
    ap.add_argument(
        "--offset-method",
        default="heuristic",
        choices=("heuristic", "first_onset", "beat_this_downbeat", "phase_search"),
    )
    ap.add_argument("--gt-tja", type=Path, default=None, help="use GT BPM timeline from .tja")
    ap.add_argument("--no-genre", action="store_true", help="skip MusiCNN (zeros style_vec)")
    ap.add_argument("--course", default="Normal", help="stage for composition sanity")
    args = ap.parse_args()

    audio = args.audio.resolve()
    if not audio.is_file():
        raise SystemExit(f"audio not found: {audio}")

    title = args.title or audio.stem
    wave = args.wave or audio.name

    t0 = time.time()
    infer = ChartInference(
        args.ckpt, device=args.device, use_genre=not args.no_genre
    )
    result = infer.run(
        audio,
        offset_sec=args.offset,
        offset_method=args.offset_method,
        gt_tja=args.gt_tja,
        title=title,
    )
    infer.export(result, args.out, title=title, wave_name=wave)

    course = args.course
    gt_comp = (
        composition_from_tja(args.gt_tja, course)
        if args.gt_tja
        else None
    )
    pred_raw = composition_from_slots(result.stage_slots.get(course, []))
    pred_exp = composition_from_tja(args.out, course)
    if gt_comp is not None:
        cmp = compare_composition(
            gt_comp, pred_raw, course=course, pred_exported=pred_exp
        )
        print(format_compare_line(cmp), flush=True)
    else:
        s = pred_raw
        print(
            f"pred_raw {course}: roll={s.roll_pct:.1f}% balloon={s.balloon_pct:.1f}% "
            f"sustained={s.sustained_pct:.1f}% (n={s.n_notes})",
            flush=True,
        )
        print(
            f"pred_export {course}: roll={pred_exp.roll_pct:.1f}% "
            f"balloon={pred_exp.balloon_pct:.1f}%",
            flush=True,
        )

    n_normal = sum(
        1
        for s in result.stage_slots.get("Normal", [])
        if s.note_idx != 0
    )
    print(
        f"ok offset={result.offset_sec:.3f} bpm={result.bpm:.1f} "
        f"beats={result.beat_backend} segments={len(result.segments)} "
        f"normal_notes={n_normal} elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    print(f"tja={args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
