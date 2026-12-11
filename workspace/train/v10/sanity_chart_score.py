"""Sanity: chart_score on 2 train + 2 val + GT self-check (e2-mel-full)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import OVERLAP_SLOTS  # noqa: E402
from train.grid import stitch_overlap_predictions  # noqa: E402
from train.songs import select_m3_songs  # noqa: E402
from train.v10.chart_metrics import chart_score, format_chart_score  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import (  # noqa: E402
    eval_chart_score,
    labels_to_full,
    load_model_from_checkpoint,
)


def _gt_self_check(ds: V10ChartDataset, sid: str, difficulty: str = "Normal") -> dict:
    from train.constants import STAGE_TO_IDX

    stage_idx = STAGE_TO_IDX[difficulty]
    indices = [
        i
        for i in range(len(ds))
        if ds.song_id_at(i) == sid and ds.stage_at(i) == stage_idx
    ]
    indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
    chunk_gt: list[list[int]] = []
    chunk_times: list[list[float]] = []
    for idx in indices:
        chunk_gt.append(ds.full_note_labels_at(idx).tolist())
        chunk_times.append(ds.chart_times_at(idx).tolist())
    gt_idx = stitch_overlap_predictions(chunk_gt, overlap_slots=OVERLAP_SLOTS)
    times = stitch_overlap_predictions(chunk_times, overlap_slots=OVERLAP_SLOTS)
    return chart_score(times, gt_idx, gt_idx, difficulty=difficulty)


def main() -> None:
    ckpt = _ROOT / "workspace/train/outputs/v10/e2-mel-full/best.pt"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(ckpt, dev)

    train_ids = select_m3_songs(split="train", require_context=True)
    val_ids = select_m3_songs(split="val", require_context=True)
    picks = {
        "TRAIN": [train_ids[0], train_ids[len(train_ids) // 2]],
        "VAL": [val_ids[0], val_ids[len(val_ids) // 2]],
    }

    print(f"checkpoint: {ckpt}")
    print()

    for split, ids in picks.items():
        g = eval_chart_score(
            model, dev, cfg, song_ids=ids, storage="mmap", batch_size=64
        )
        print(f"=== {split} pred vs GT ({format_chart_score(g)}) ===")
        for sid, m in g["per_song"].items():
            print(f"  {sid}")
            print(f"    {format_chart_score(m)}")
        print()

        ds = V10ChartDataset(ids, **v10_dataset_kwargs(cfg, "mmap"))
        print(f"=== {split} GT self-check ===")
        for sid in ids:
            m = _gt_self_check(ds, sid)
            print(f"  {sid}")
            print(f"    {format_chart_score(m)}")
        print()


if __name__ == "__main__":
    main()
