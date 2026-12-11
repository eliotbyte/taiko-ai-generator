#!/usr/bin/env python3
"""Generate pred + copy GT .tja for golden play-test set."""

from __future__ import annotations

import argparse
import json
import shutil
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
from train.constants import STAGES  # noqa: E402

HOLDOUT = _ROOT / "workspace" / "data" / "test_holdout.json"
UNIFIED = _ROOT / "workspace" / "data" / "unified.jsonl"
OUT_M4 = _ROOT / "workspace" / "train" / "outputs" / "m4" / "golden"
OUT_V05 = _ROOT / "workspace" / "train" / "outputs" / "v05" / "golden"
OUT_V07 = _ROOT / "workspace" / "train" / "outputs" / "v07" / "golden"
OUT_V08 = _ROOT / "workspace" / "train" / "outputs" / "v08" / "golden"
OUT_V09 = _ROOT / "workspace" / "train" / "outputs" / "v09" / "golden"
DEFAULT_V05_CKPT = _ROOT / "workspace" / "train" / "outputs" / "v05" / "v05_best.pt"
DEFAULT_V05_CKPT_FALLBACK = _ROOT / "workspace" / "train" / "outputs" / "v05" / "v05_donka_ar.pt"
DEFAULT_V07_CKPT = _ROOT / "workspace" / "train" / "outputs" / "v07" / "v07_best.pt"
DEFAULT_V07_CKPT_FALLBACK = _ROOT / "workspace" / "train" / "outputs" / "v07" / "v07_slot_ar.pt"
DEFAULT_V08_CKPT = _ROOT / "workspace" / "train" / "outputs" / "v08" / "v08_best.pt"
DEFAULT_V08_CKPT_FALLBACK = _ROOT / "workspace" / "train" / "outputs" / "v08" / "v08_slot_ar.pt"
DEFAULT_V09_CKPT = _ROOT / "workspace" / "train" / "outputs" / "v09" / "v09_best.pt"
DEFAULT_V05_DIFF = (
    _ROOT / "workspace" / "train" / "outputs" / "v05" / "difficulty_normal.json"
)


def load_unified() -> dict[str, dict]:
    out: dict[str, dict] = {}
    with UNIFIED.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


def safe_name(song_id: str) -> str:
    return song_id.replace("/", "__").replace("\\", "__")


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def make_infer(args: argparse.Namespace):
    if args.model == "v09":
        from inference.pipeline_v09 import V09EventChartInference  # noqa: E402

        ckpt = args.ckpt or DEFAULT_V09_CKPT
        if not ckpt.is_file():
            raise FileNotFoundError(f"v09 checkpoint not found: {ckpt}")
        infer = V09EventChartInference.from_checkpoint(ckpt, device=args.device)
        return infer, {}, ("Normal",)
    if args.model == "v08":
        from inference.pipeline_v08 import V08SlotARChartInference  # noqa: E402
        from train.v05_dataset import load_difficulty_scores  # noqa: E402

        ckpt = args.ckpt or DEFAULT_V08_CKPT
        if not ckpt.is_file():
            ckpt = DEFAULT_V08_CKPT_FALLBACK
        diff = load_difficulty_scores(args.difficulty_json or DEFAULT_V05_DIFF)
        infer = V08SlotARChartInference.from_checkpoint(ckpt, device=args.device)
        return infer, diff, ("Normal",)
    if args.model == "v07":
        from inference.pipeline_v07 import V07SlotARChartInference  # noqa: E402
        from train.v05_dataset import load_difficulty_scores  # noqa: E402

        ckpt = args.ckpt or DEFAULT_V07_CKPT
        if not ckpt.is_file():
            ckpt = DEFAULT_V07_CKPT_FALLBACK
        diff = load_difficulty_scores(args.difficulty_json or DEFAULT_V05_DIFF)
        infer = V07SlotARChartInference.from_checkpoint(ckpt, device=args.device)
        return infer, diff, ("Normal",)
    if args.model == "v05":
        from inference.pipeline_v05 import V05ARChartInference  # noqa: E402
        from train.v05_dataset import load_difficulty_scores  # noqa: E402

        ckpt = args.ckpt or DEFAULT_V05_CKPT
        if not ckpt.is_file():
            ckpt = DEFAULT_V05_CKPT_FALLBACK
        diff = load_difficulty_scores(args.difficulty_json or DEFAULT_V05_DIFF)
        infer = V05ARChartInference.from_checkpoint(ckpt, device=args.device)
        return infer, diff, ("Normal",)
    ckpt = args.ckpt or DEFAULT_CKPT
    infer = ChartInference(ckpt, device=args.device, use_genre=not args.no_genre)
    return infer, {}, tuple(STAGES)


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        choices=("m4", "v05", "v07", "v08", "v09"),
        default="m4",
        help="m4=cascade, v05=GAP AR, v07/v08=slot AR, v09=event AR (Normal only)",
    )
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument(
        "--difficulty-json",
        type=Path,
        default=None,
        help="v05 per-song difficulty (default: outputs/v05/difficulty_normal.json)",
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--no-genre", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    holdout = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    golden = holdout["golden_ids"]
    if args.limit:
        golden = golden[: args.limit]

    unified = load_unified()
    if args.out_dir:
        out = args.out_dir
    elif args.model == "v09":
        out = OUT_V09
    elif args.model == "v08":
        out = OUT_V08
    elif args.model == "v07":
        out = OUT_V07
    elif args.model == "v05":
        out = OUT_V05
    else:
        out = OUT_M4
    out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    infer, diff_scores, stages = make_infer(args)

    for i, sid in enumerate(golden):
        rec = unified.get(sid)
        if rec is None:
            print(f"skip missing {sid}", flush=True)
            continue
        slug = safe_name(sid)
        audio = _ROOT / rec["audio_path"].replace("\\", "/")
        gt_tja = _ROOT / rec["tja_path"].replace("\\", "/")
        pred_path = out / f"{slug}_pred.tja"
        gt_path = out / f"{slug}_gt.tja"

        print(f"[{i + 1}/{len(golden)}] {sid}", flush=True)
        t0 = time.time()
        run_kw: dict = {
            "offset_sec": float(rec["offset"]),
            "gt_tja": gt_tja,
        }
        if diff_scores:
            ds = float(diff_scores.get(sid, 0.5))
            run_kw["difficulty"] = ds
            print(f"  difficulty={ds:.3f} (GT Normal chart)", flush=True)
        result = infer.run(audio, **run_kw)
        composition: dict[str, dict] = {}
        for stage in stages:
            gt_comp = composition_from_tja(gt_tja, stage)
            pred_raw = composition_from_slots(result.stage_slots.get(stage, []))
            cmp = compare_composition(gt_comp, pred_raw, course=stage)
            composition[stage] = cmp.to_dict()
            if stage == "Normal":
                print(f"  {format_compare_line(cmp)}", flush=True)

        wave = Path(rec["audio_path"]).name
        title = sid.split("/")[-1]
        infer.export(result, pred_path, title=title, wave_name=wave)

        for stage in stages:
            composition[stage]["pred_exported"] = composition_from_tja(
                pred_path, stage
            ).to_dict()
        shutil.copy2(gt_tja, gt_path)

        entry: dict = {
                "id": sid,
                "title": title,
                "audio": rec["audio_path"].replace("\\", "/"),
                "gt_tja": f"golden/{slug}_gt.tja",
                "pred_tja": f"golden/{slug}_pred.tja",
                "offset": result.offset_sec,
                "bpm": result.bpm,
                "elapsed_sec": round(time.time() - t0, 1),
                "model": args.model,
                "composition": composition,
            }
        if diff_scores:
            entry["difficulty_score"] = float(diff_scores.get(sid, 0.5))
            entry["difficulty_source"] = "gt_normal_chart"
        manifest.append(entry)

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"done {len(manifest)} songs -> {out}", flush=True)


if __name__ == "__main__":
    main()
