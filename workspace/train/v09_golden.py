"""Full-song golden eval for v0.9: cache features → event generate → slot metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from train.chart_boredom import aggregate_boredom, boredom_from_slots, default_normalization_anchors
from train.golden_pattern import aggregate_pattern_metrics, slot_pattern_metrics
from train.grid import GridSlot
from train.metrics import onset_f1, slots_to_events, unified_events_to_chart
from train.songs import load_golden_ids, load_unified_index
from train.v01_labels import V01_TO_FULL
from train.v09_dataset import V09SongDataset
from train.v09_tokens import event_tokens_to_labels

_ROOT = Path(__file__).resolve().parents[2]
V01_STAGE = "Normal"


def v01_labels_to_slots(labels: np.ndarray, chart_times: np.ndarray) -> list[GridSlot]:
    """Map v01 REST/DON/KA labels onto GridSlots with full note indices."""
    note_idx = V01_TO_FULL[np.asarray(labels, dtype=np.int64)]
    n = min(len(note_idx), len(chart_times))
    slots: list[GridSlot] = []
    for i in range(n):
        slots.append(
            GridSlot(
                chart_time=float(chart_times[i]),
                padded_time=float(chart_times[i]),
                note_idx=int(note_idx[i]),
                gogo=0,
                scroll_bucket=3,
            )
        )
    return slots


def _slot_tol_ms(chart_times: np.ndarray) -> float:
    """±1 slot tolerance from median grid period (design default)."""
    t = np.asarray(chart_times, dtype=np.float64)
    if t.size < 2:
        return 25.0
    dt = np.diff(t)
    dt = dt[dt > 1e-4]
    if dt.size == 0:
        return 25.0
    return float(np.median(dt) * 1000.0)


def _density(n_notes: int, n_slots: int) -> float:
    return float(n_notes) / max(n_slots, 1)


def _alternation_from_slots(slots: list[GridSlot]) -> float:
    types = [s.note_idx for s in slots if s.note_idx in (V01_TO_FULL[1], V01_TO_FULL[2])]
    if len(types) < 2:
        return 0.0
    arr = np.asarray(types)
    return float((arr[1:] != arr[:-1]).mean())


@torch.no_grad()
def eval_golden_v09(
    model: torch.nn.Module,
    device: torch.device | str,
    *,
    golden_ids: list[str] | None = None,
    limit: int | None = None,
    storage: str = "mmap",
    max_steps: int = 1024,
    difficulty: str = V01_STAGE,
) -> dict:
    """Decode golden songs from the Normal cache and score playability metrics."""
    device = torch.device(device)
    unified = load_unified_index()
    ids = sorted(golden_ids or load_golden_ids())
    if limit is not None:
        ids = ids[: max(0, int(limit))]

    ds = V09SongDataset(ids, storage=storage)
    model.eval()

    totals = {"tp": 0, "fp": 0, "fn": 0}
    per_song: dict[str, dict] = {}
    boredom_per_song: dict[str, dict] = {}
    norm = default_normalization_anchors()

    for i in range(len(ds)):
        ex = ds.load_eval_example(i)
        sid = ex["song_id"]
        rec = unified.get(sid)
        if rec is None or difficulty not in rec.get("difficulties", {}):
            continue

        n_slots = int(ex["n_slots"])
        chart_times = np.asarray(ex["chart_times"][:n_slots], dtype=np.float32)
        batch = {
            k: v.unsqueeze(0).to(device)
            for k, v in ex.items()
            if k in ("slot_mel", "slot_onset", "slot_bpm", "audio_mask")
        }
        tokens = model.generate(**batch, max_steps=max_steps)[0].detach().cpu().numpy()
        pred_v01 = event_tokens_to_labels(tokens, n_slots)
        slots = v01_labels_to_slots(pred_v01, chart_times)

        times = [s.chart_time for s in slots]
        pred_idx = [s.note_idx for s in slots]
        gt_events = unified_events_to_chart(
            rec["difficulties"][difficulty]["events"], collapse=True
        )
        pred_events = slots_to_events(times, pred_idx, collapse=True)
        tol_ms = _slot_tol_ms(chart_times)
        m = onset_f1(pred_events, gt_events, tol_ms=tol_ms, type_aware=True)
        timing = onset_f1(pred_events, gt_events, tol_ms=tol_ms, type_aware=False)
        pat = slot_pattern_metrics(slots)
        bore = boredom_from_slots(
            slots, norm_low=norm["low_raw"], norm_high=norm["high_raw"]
        )
        alt = _alternation_from_slots(slots)
        dens_pred = _density(len(pred_events), n_slots)
        dens_gt = _density(len(gt_events), n_slots)

        totals["tp"] += m["tp"]
        totals["fp"] += m["fp"]
        totals["fn"] += m["fn"]
        boredom_per_song[sid] = bore
        per_song[sid] = {
            **m,
            **pat,
            "timing_f1": timing["f1"],
            "type_macro_f1": m["f1"],
            "density_pred": dens_pred,
            "density_gt": dens_gt,
            "density_err": abs(dens_pred - dens_gt),
            "alternation": alt,
            "boredom": bore,
            "tol_ms": tol_ms,
            "n_gt": len(gt_events),
            "n_pred": len(pred_events),
            "n_slots": n_slots,
        }

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * recall / (prec + recall) if prec + recall else 0.0
    dens_err = (
        float(np.mean([r["density_err"] for r in per_song.values()])) if per_song else 0.0
    )
    alt_mean = (
        float(np.mean([r["alternation"] for r in per_song.values()])) if per_song else 0.0
    )
    timing_f1 = (
        float(np.mean([r["timing_f1"] for r in per_song.values()])) if per_song else 0.0
    )

    return {
        "difficulty": difficulty,
        "n_songs": len(per_song),
        "golden_f1": f1,
        "timing_f1": timing_f1,
        "type_macro_f1": f1,
        "precision": prec,
        "recall": recall,
        "density_err": dens_err,
        "alternation": alt_mean,
        "totals": totals,
        "pattern": aggregate_pattern_metrics(per_song),
        "boredom": aggregate_boredom(boredom_per_song),
        "per_song": per_song,
        "root": str(_ROOT),
    }


def format_golden_v09(g: dict) -> str:
    pat = g.get("pattern") or {}
    bore = g.get("boredom") or {}
    return (
        f"golden_f1={g.get('golden_f1', 0):.3f} "
        f"timing_f1={g.get('timing_f1', 0):.3f} "
        f"dens_err={g.get('density_err', 0):.4f} "
        f"alt={g.get('alternation', 0):.2f} "
        f"ka={pat.get('ka_ratio', 0):.2f} "
        f"bars={pat.get('unique_bars', 0)}/{pat.get('n_bars', 0)} "
        f"top={pat.get('top_bar_pct', 0):.0%} "
        f"boredom={bore.get('boredom_score', 0):.2f} "
        f"n={g.get('n_songs', 0)}"
    )
