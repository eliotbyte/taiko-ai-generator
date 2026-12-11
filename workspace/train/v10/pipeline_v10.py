#!/usr/bin/env python3
"""v10 inference: stitch + roll repair → multi-course .tja."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from inference.tja_export import export_tja  # noqa: E402
from train.constants import OVERLAP_SLOTS, STAGE_TO_IDX, STAGES  # noqa: E402
from train.dataset import load_unified_index  # noqa: E402
from train.grid import GridSlot  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import load_model_from_checkpoint  # noqa: E402
from train.v10.roll_grammar import (  # noqa: E402
    decode_slot_predictions,
    stitch_decode_with_gap_fill,
)


def _slots_from_pred(
    times: list[float], pred_idx: list[int]
) -> list[GridSlot]:
    out: list[GridSlot] = []
    for t, ni in zip(times, pred_idx):
        out.append(
            GridSlot(
                chart_time=float(t),
                padded_time=float(t),
                note_idx=int(ni),
                gogo=0,
                scroll_bucket=2,  # 1.0x
            )
        )
    return out


@torch.no_grad()
def predict_course(
    model,
    cfg,
    ds: V10ChartDataset,
    indices: list[int],
    device: torch.device,
    batch_size: int,
) -> tuple[list[float], list[int]]:
    indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
    tensors = [ds[idx] for idx in indices]
    keys = list(tensors[0].keys())
    stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
    loader = DataLoader(
        TensorDataset(*stacked.values()), batch_size=batch_size, shuffle=False
    )
    chunk_gated: list[list[int]] = []
    chunk_ungated: list[list[int]] = []
    chunk_times: list[list[float]] = []
    offset = 0
    thr = float(getattr(cfg, "presence_threshold", 0.20))
    for bt in loader:
        batch = {k: bt[i].to(device) for i, k in enumerate(keys)}
        out = model(batch)
        gated, ungated = decode_slot_predictions(
            out["note_logits"],
            out.get("presence_logits"),
            class_set=cfg.class_set,
            presence_threshold=thr,
            repair=False,
            fill_gaps=False,
            return_ungated=True,
        )
        for j in range(gated.shape[0]):
            idx = indices[offset + j]
            chunk_gated.append(gated[j].tolist())
            chunk_ungated.append(ungated[j].tolist())
            chunk_times.append(ds.chart_times_at(idx).tolist())
        offset += gated.shape[0]
    return stitch_decode_with_gap_fill(
        chunk_gated,
        chunk_ungated,
        chunk_times,
        overlap_slots=0,
        gap_s=0.75,
        repair=cfg.class_set != "v01",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="v10 chart → .tja")
    ap.add_argument("--song-id", required=True, help="unified song id")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--title", default=None)
    ap.add_argument("--wave", default=None)
    args = ap.parse_args()

    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, cfg = load_model_from_checkpoint(args.ckpt, device)
    model.eval()

    unified = load_unified_index()
    if args.song_id not in unified:
        raise SystemExit(f"song not in unified index: {args.song_id}")
    rec = unified[args.song_id]
    stages = tuple(cfg.stages) if cfg.stages else STAGES

    ds = V10ChartDataset(
        [args.song_id], **{**v10_dataset_kwargs(cfg, "mmap"), "stages": stages}
    )
    by_stage: dict[int, list[int]] = {}
    for i in range(len(ds)):
        by_stage.setdefault(ds.stage_at(i), []).append(i)

    stage_slots: dict[str, list[GridSlot]] = {}
    for course in stages:
        si = STAGE_TO_IDX[course]
        indices = by_stage.get(si)
        if not indices:
            print(f"warn: no chunks for {course}", flush=True)
            stage_slots[course] = []
            continue
        times, pred = predict_course(
            model, cfg, ds, indices, device, args.batch_size
        )
        stage_slots[course] = _slots_from_pred(times, pred)
        n_hit = sum(1 for s in stage_slots[course] if s.note_idx > 0)
        print(f"{course}: slots={len(times)} hits={n_hit}", flush=True)

    title = args.title or Path(args.song_id).name
    wave = args.wave or Path(rec.get("audio", "audio.ogg")).name
    offset = float(rec.get("offset", 0.0))
    bpm = float(rec.get("bpm", 120.0))
    # Prefer first available difficulty BPM from unified if present
    for course in stages:
        diff = rec.get("difficulties", {}).get(course)
        if diff and "bpm" in diff:
            bpm = float(diff["bpm"])
            break

    export_tja(
        args.out,
        title=title,
        wave_name=wave,
        offset_sec=offset,
        bpm=bpm,
        stage_slots=stage_slots,
    )
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
