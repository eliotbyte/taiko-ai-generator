#!/usr/bin/env python3
"""Diagnose e3-mel-v04: confusion, pred mass, composition, chart_score breakdown."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import (  # noqa: E402
    NOTE_CLASSES,
    OVERLAP_SLOTS,
    STAGE_TO_IDX,
)
from train.grid import stitch_overlap_predictions  # noqa: E402
from train.songs import load_golden_ids  # noqa: E402
from train.v04_labels import V04_NOTE_CLASSES  # noqa: E402
from train.v10.chart_metrics import chart_score, format_chart_score  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import (  # noqa: E402
    confusion_matrix,
    labels_to_full,
    load_model_from_checkpoint,
    metrics_from_cm,
)
from inference.chart_composition import (  # noqa: E402
    compare_composition,
    composition_from_slots,
)
from train.grid import GridSlot  # noqa: E402


def _slots(times, idxs):
    return [
        GridSlot(
            chart_time=float(t),
            padded_time=float(t),
            note_idx=int(i),
            gogo=0,
            scroll_bucket=0,
        )
        for t, i in zip(times, idxs)
    ]


@torch.no_grad()
def main() -> None:
    ckpt = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "workspace/train/outputs/v10/e3-mel-v04/best.pt"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(ckpt, device)
    names = V04_NOTE_CLASSES if cfg.class_set == "v04" else NOTE_CLASSES
    print(f"ckpt={ckpt}")
    print(f"class_set={cfg.class_set} audio={cfg.audio_tower} device={device}")
    print()

    # --- val chunk confusion ---
    from train.songs import select_m3_songs

    val_ids = select_m3_songs(split="val", require_context=True)[:40]
    val_ds = V10ChartDataset(val_ids, **v10_dataset_kwargs(cfg, "mmap"))
    n_cls = len(names)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    pred_hist = Counter()
    gt_hist = Counter()
    loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model(batch)["note_logits"].argmax(-1).cpu().numpy().reshape(-1)
        gt = batch["note_labels"].cpu().numpy().reshape(-1)
        cm += confusion_matrix(pred, gt, n_cls)
        for p in pred:
            pred_hist[names[int(p)]] += 1
        for g in gt:
            gt_hist[names[int(g)]] += 1
    m = metrics_from_cm(cm, cfg.class_set)
    print("=== VAL chunk (40 songs) ===")
    print(
        f"slot_acc={m['slot_acc']:.3f} macro_f1_no_rest={m['macro_f1_no_rest']:.3f}"
    )
    print("per_class_recall:")
    for k, v in m["per_class_recall"].items():
        print(f"  {k:14s} {v:.3f}")
    total_p = sum(pred_hist.values()) or 1
    total_g = sum(gt_hist.values()) or 1
    print("pred mass % | gt mass %:")
    for name in names:
        pp = 100.0 * pred_hist[name] / total_p
        gg = 100.0 * gt_hist[name] / total_g
        print(f"  {name:14s} pred={pp:5.1f}%  gt={gg:5.1f}%")
    print()

    # --- golden stitched ---
    ids = sorted(load_golden_ids())
    ds = V10ChartDataset(ids, **v10_dataset_kwargs(cfg, "mmap"))
    stage = STAGE_TO_IDX["Normal"]
    by_song: dict[str, list[int]] = {}
    for i in range(len(ds)):
        if ds.stage_at(i) != stage:
            continue
        by_song.setdefault(ds.song_id_at(i), []).append(i)

    print("=== GOLDEN10 stitched ===")
    rows = []
    for sid, indices in sorted(by_song.items()):
        indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
        tensors = [ds[idx] for idx in indices]
        keys = list(tensors[0].keys())
        stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
        loader = DataLoader(
            TensorDataset(*stacked.values()), batch_size=64, shuffle=False
        )
        chunk_preds: list[list[int]] = []
        chunk_gt: list[list[int]] = []
        chunk_times: list[list[float]] = []
        offset = 0
        for bt in loader:
            batch = {k: bt[i].to(device) for i, k in enumerate(keys)}
            pred = model(batch)["note_logits"].argmax(-1).cpu().numpy()
            for j in range(pred.shape[0]):
                idx = indices[offset + j]
                chunk_preds.append(labels_to_full(pred[j], cfg.class_set).tolist())
                chunk_gt.append(ds.full_note_labels_at(idx).tolist())
                chunk_times.append(ds.chart_times_at(idx).tolist())
            offset += pred.shape[0]
        pred_i = stitch_overlap_predictions(chunk_preds, overlap_slots=OVERLAP_SLOTS)
        gt_i = stitch_overlap_predictions(chunk_gt, overlap_slots=OVERLAP_SLOTS)
        times = stitch_overlap_predictions(chunk_times, overlap_slots=OVERLAP_SLOTS)
        sc = chart_score(times, pred_i, gt_i, difficulty="Normal")
        pred_c = composition_from_slots(_slots(times, pred_i))
        gt_c = composition_from_slots(_slots(times, gt_i))
        cmp = compare_composition(gt_c, pred_c, course="Normal")
        pc = Counter(NOTE_CLASSES[i] for i in pred_i)
        n = len(pred_i) or 1
        top_pred = ", ".join(
            f"{k}={100*v/n:.0f}%" for k, v in pc.most_common(5)
        )
        print(f"{sid}")
        print(f"  {format_chart_score(sc)}")
        print(
            f"  sustained pred={pred_c.sustained_pct:.1f}% gt={gt_c.sustained_pct:.1f}% "
            f"notes pred={pred_c.n_notes} gt={gt_c.n_notes} "
            f"ok={cmp.generation_ok} flags={list(cmp.flags) or '-'}"
        )
        print(f"  top pred: {top_pred}")
        rows.append(
            {
                "song": sid,
                "chart_score": sc["chart_score"],
                "presence_f1": sc["presence_f1"],
                "type_macro_f1": sc["type_macro_f1"],
                "roll_integrity": sc["roll_integrity"],
                "onset_f1": sc["onset_f1"],
                "gate": sc["composition_gate"],
                "flags": list(cmp.flags),
                "sustained_pred": pred_c.sustained_pct,
                "sustained_gt": gt_c.sustained_pct,
                "n_pred": pred_c.n_notes,
                "n_gt": gt_c.n_notes,
                "pred_top": dict(pc.most_common(8)),
            }
        )

    out = Path("workspace/train/outputs/v10/e3-mel-v04/diagnose.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "checkpoint": str(ckpt),
                "val_macro_f1": m["macro_f1_no_rest"],
                "val_recall": m["per_class_recall"],
                "val_pred_mass": {k: pred_hist[k] for k in names},
                "val_gt_mass": {k: gt_hist[k] for k in names},
                "golden": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
