"""Golden-set eval: export-style F1 + raw composition (full inference)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from inference.chart_composition import (
    compare_composition,
    composition_from_slots,
    composition_from_tja,
)
from inference.pipeline import ChartInference
from inference.tja_export import collapse_slots_for_export
from train.chart_boredom import aggregate_boredom, boredom_from_slots, default_normalization_anchors
from train.golden_pattern import aggregate_pattern_metrics, slot_pattern_metrics
from train.metrics import onset_f1, slots_to_events, unified_events_to_chart
from train.songs import load_golden_ids

_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = _ROOT / "workspace" / "train" / "outputs" / "m4" / "golden"
UNIFIED = _ROOT / "workspace" / "data" / "unified.jsonl"


def _load_unified() -> dict[str, dict]:
    out: dict[str, dict] = {}
    with UNIFIED.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


def _safe_slug(song_id: str) -> str:
    return song_id.replace("/", "__").replace("\\", "__")


@torch.no_grad()
def eval_golden_inference(
    infer: ChartInference,
    *,
    difficulty: str = "Normal",
    golden_ids: list[str] | None = None,
    unified: dict[str, dict] | None = None,
    difficulty_scores: dict[str, float] | None = None,
) -> dict:
    """Run full-song cascade inference; F1 on collapsed export slots vs GT."""
    unified = unified or _load_unified()
    golden_ids = sorted(golden_ids or load_golden_ids())

    totals = {"tp": 0, "fp": 0, "fn": 0}
    per_song: dict[str, dict] = {}
    n_bad_comp = 0
    norm = default_normalization_anchors()
    b_low = norm["low_raw"]
    b_high = norm["high_raw"]
    boredom_per_song: dict[str, dict] = {}

    for sid in golden_ids:
        rec = unified.get(sid)
        if rec is None:
            continue
        audio = _ROOT / rec["audio_path"].replace("\\", "/")
        gt_tja = _ROOT / rec["tja_path"].replace("\\", "/")
        if not audio.is_file():
            continue

        run_kw: dict = {
            "offset_sec": float(rec["offset"]),
            "gt_tja": gt_tja,
        }
        if difficulty_scores is not None:
            run_kw["difficulty"] = float(difficulty_scores.get(sid, 0.5))

        result = infer.run(audio, **run_kw)
        raw_slots = result.stage_slots.get(difficulty, [])
        exp_slots = collapse_slots_for_export(raw_slots)

        gt_comp = composition_from_tja(gt_tja, difficulty)
        raw_comp = composition_from_slots(raw_slots)
        cmp = compare_composition(gt_comp, raw_comp, course=difficulty)

        times = [s.chart_time for s in exp_slots]
        pred_idx = [s.note_idx for s in exp_slots]
        gt_events = unified_events_to_chart(
            rec["difficulties"][difficulty]["events"], collapse=True
        )
        pred_events = slots_to_events(times, pred_idx, collapse=True)
        m = onset_f1(pred_events, gt_events, type_aware=True)
        pat = slot_pattern_metrics(raw_slots)
        bore = boredom_from_slots(raw_slots, norm_low=b_low, norm_high=b_high)
        boredom_per_song[sid] = bore

        totals["tp"] += m["tp"]
        totals["fp"] += m["fp"]
        totals["fn"] += m["fn"]
        if not cmp.generation_ok:
            n_bad_comp += 1

        per_song[sid] = {
            **m,
            **pat,
            "boredom": bore,
            "n_gt": len(gt_events),
            "n_pred_export": len(pred_events),
            "n_pred_raw": raw_comp.n_notes,
            "difficulty_score": run_kw.get("difficulty"),
            "composition_ok": cmp.generation_ok,
            "sustained_pred_raw": raw_comp.sustained_pct,
            "sustained_gt": gt_comp.sustained_pct,
            "flags": list(cmp.flags),
        }

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    return {
        "difficulty": difficulty,
        "n_songs": len(per_song),
        "golden_f1": f1,
        "precision": prec,
        "recall": rec,
        "totals": totals,
        "composition_bad": n_bad_comp,
        "pattern": aggregate_pattern_metrics(per_song),
        "boredom": aggregate_boredom(boredom_per_song),
        "per_song": per_song,
    }


def eval_golden_from_model(
    model: torch.nn.Module,
    device: torch.device,
    **kwargs,
) -> dict:
    from train.model import SongContextGridModel

    if isinstance(model, SongContextGridModel):
        from inference.pipeline_context import ContextChartInference

        infer = ContextChartInference.from_model(model, device=str(device))
    else:
        try:
            from train.v09_model import V09EventModel

            if isinstance(model, V09EventModel):
                from train.v09_golden import eval_golden_v09

                return eval_golden_v09(
                    model,
                    device,
                    golden_ids=kwargs.get("golden_ids"),
                    limit=kwargs.get("limit"),
                    difficulty=kwargs.get("difficulty", "Normal"),
                    storage=kwargs.get("storage", "mmap"),
                    max_steps=int(kwargs.get("max_steps", 1024)),
                )
        except ImportError:
            pass
        try:
            from train.v10.model import TaikoSlotModelV10

            if isinstance(model, TaikoSlotModelV10):
                from train.v10.eval import eval_golden_v10

                cfg = getattr(model, "cfg", None)
                if cfg is None:
                    raise ValueError("TaikoSlotModelV10 missing cfg")
                return eval_golden_v10(
                    model,
                    device,
                    cfg,
                    golden_ids=kwargs.get("golden_ids"),
                    difficulty=kwargs.get("difficulty", "Normal"),
                    storage=kwargs.get("storage", "mmap"),
                    batch_size=int(kwargs.get("batch_size", 64)),
                    limit=kwargs.get("limit"),
                )
        except ImportError:
            pass
        try:
            from train.v08_model import V08SlotARModel

            if isinstance(model, V08SlotARModel):
                from inference.pipeline_v08 import V08SlotARChartInference

                infer = V08SlotARChartInference.from_model(model, device=str(device))
                return eval_golden_inference(infer, **kwargs)
        except ImportError:
            pass
        try:
            from train.v07_model import V07SlotARModel

            if isinstance(model, V07SlotARModel):
                from inference.pipeline_v07 import V07SlotARChartInference

                infer = V07SlotARChartInference.from_model(model, device=str(device))
                return eval_golden_inference(infer, **kwargs)
        except ImportError:
            pass
        try:
            from train.v05_model import V05ARChartModel

            if isinstance(model, V05ARChartModel):
                from inference.pipeline_v05 import V05ARChartInference

                infer = V05ARChartInference.from_model(model, device=str(device))
                return eval_golden_inference(infer, **kwargs)
        except ImportError:
            pass
        try:
            from train.v04_model import ARChartModel

            if isinstance(model, ARChartModel):
                from inference.pipeline_v04 import ARChartInference

                infer = ARChartInference.from_model(model, device=str(device))
                return eval_golden_inference(infer, **kwargs)
        except ImportError:
            pass
        infer = ChartInference.from_model(model, device=str(device))
    return eval_golden_inference(infer, **kwargs)
