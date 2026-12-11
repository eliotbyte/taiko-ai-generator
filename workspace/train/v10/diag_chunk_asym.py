#!/usr/bin/env python3
"""Per-chunk hit asymmetry + intro density (first 8s)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
_v10 = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if Path(p).resolve() != Path(_v10).resolve()]
sys.path.insert(0, str(_WS))

from train.constants import (  # noqa: E402
    NOTE_TO_IDX,
    OVERLAP_SLOTS,
    SLOTS_PER_CHUNK,
    STAGE_TO_IDX,
)
from train.grid import stitch_overlap_predictions  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import load_model_from_checkpoint  # noqa: E402
from train.v10.roll_grammar import decode_slot_predictions, repair_roll_spans  # noqa: E402

REST = NOTE_TO_IDX["REST"]
HALF = SLOTS_PER_CHUNK // 2


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        _ROOT / "workspace/train/outputs/v10/t15-v04-stabilize/best.pt"
    )
    difficulty = sys.argv[2] if len(sys.argv) > 2 else "Normal"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(ckpt, device)
    model.eval()
    ids = [
        e["id"]
        for e in json.loads(
            (_ROOT / "workspace/train/outputs/v09/golden_strip/manifest.json").read_text(
                encoding="utf-8"
            )
        )
    ]
    ds = V10ChartDataset(
        ids, **{**v10_dataset_kwargs(cfg, "mmap"), "stages": tuple(cfg.stages)}
    )
    stage_idx = STAGE_TO_IDX[difficulty]
    thr = float(getattr(cfg, "presence_threshold", 0.35))

    by_song: dict[str, list[int]] = {}
    for i in range(len(ds)):
        if ds.stage_at(i) != stage_idx:
            continue
        by_song.setdefault(ds.song_id_at(i), []).append(i)

    half_gt = []
    half_pred = []
    intro_gt = []
    intro_pred = []

    for sid, indices in sorted(by_song.items()):
        indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
        tensors = [ds[idx] for idx in indices]
        keys = list(tensors[0].keys())
        stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
        loader = DataLoader(
            TensorDataset(*stacked.values()), batch_size=64, shuffle=False
        )
        cp: list[list[int]] = []
        cg: list[list[int]] = []
        ct: list[list[float]] = []
        offset = 0
        with torch.no_grad():
            for batch_tuple in loader:
                batch = {k: batch_tuple[i].to(device) for i, k in enumerate(keys)}
                out = model(batch)
                full = decode_slot_predictions(
                    out["note_logits"],
                    out.get("presence_logits"),
                    class_set=cfg.class_set,
                    presence_threshold=thr,
                    repair=True,
                )
                bs = full.shape[0]
                for j in range(bs):
                    idx = indices[offset + j]
                    p = full[j]
                    g = ds.full_note_labels_at(idx)
                    half_pred.append(
                        (
                            float((p[:HALF] != REST).mean()),
                            float((p[HALF:] != REST).mean()),
                        )
                    )
                    half_gt.append(
                        (
                            float((g[:HALF] != REST).mean()),
                            float((g[HALF:] != REST).mean()),
                        )
                    )
                    cp.append(p.tolist())
                    cg.append(g.tolist())
                    ct.append(ds.chart_times_at(idx).tolist())
                offset += bs

        pred = np.asarray(
            repair_roll_spans(
                stitch_overlap_predictions(cp, overlap_slots=OVERLAP_SLOTS)
            ),
            dtype=np.int64,
        )
        gt = np.asarray(
            stitch_overlap_predictions(cg, overlap_slots=OVERLAP_SLOTS), dtype=np.int64
        )
        times = np.asarray(
            stitch_overlap_predictions(ct, overlap_slots=OVERLAP_SLOTS),
            dtype=np.float64,
        )
        t0 = float(times[0])
        mask = times < t0 + 8.0
        intro_gt.append(float((gt[mask] != REST).mean()) if mask.any() else 0.0)
        intro_pred.append(float((pred[mask] != REST).mean()) if mask.any() else 0.0)

    def avg_half(rows: list[tuple[float, float]]) -> tuple[float, float, float]:
        a = np.mean([r[0] for r in rows])
        b = np.mean([r[1] for r in rows])
        return float(a), float(b), float(a - b)

    print(f"ckpt={ckpt.name} stage={difficulty} chunks={len(half_gt)}")
    ga, gb, gd = avg_half(half_gt)
    pa, pb, pd = avg_half(half_pred)
    print(f"chunk half hit-rate  GT  first16={ga:.3f} last16={gb:.3f} delta={gd:+.3f}")
    print(f"chunk half hit-rate PRED first16={pa:.3f} last16={pb:.3f} delta={pd:+.3f}")
    print(
        f"intro 0-8s hit-rate GT={np.mean(intro_gt):.3f} PRED={np.mean(intro_pred):.3f} "
        f"(delta={np.mean(intro_pred)-np.mean(intro_gt):+.3f})"
    )


if __name__ == "__main__":
    main()
