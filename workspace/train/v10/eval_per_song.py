"""Quick per-song macro_f1 on train vs val chunks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.songs import select_m3_songs  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import (  # noqa: E402
    eval_v10_dataset,
    format_metrics,
    load_model_from_checkpoint,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--n-songs", type=int, default=2)
    ap.add_argument("--full", action="store_true", help="also eval entire train/val splits")
    ap.add_argument("--device", default="auto")
    cli = ap.parse_args()

    dev = torch.device(
        "cuda"
        if cli.device == "auto" and torch.cuda.is_available()
        else cli.device
        if cli.device != "auto"
        else "cpu"
    )
    model, cfg = load_model_from_checkpoint(cli.checkpoint, dev)

    train_ids = select_m3_songs(split="train", require_context=True)
    val_ids = select_m3_songs(split="val", require_context=True)
    n = cli.n_songs

    print(f"checkpoint: {cli.checkpoint}")
    print()

    for split, ids in [("TRAIN", train_ids), ("VAL", val_ids)]:
        picks = [ids[0], ids[len(ids) // 2]][:n]
        for sid in picks:
            ds = V10ChartDataset([sid], **v10_dataset_kwargs(cfg, "mmap"))
            m = eval_v10_dataset(
                model, ds, dev, class_set=cfg.class_set, batch_size=256
            )
            rec = m["per_class_recall"]
            print(f"{split} | {sid}")
            print(f"  chunks={len(ds)}  {format_metrics(m)}")
            print(
                f"  REST={rec['REST']:.3f} DON={rec['DON']:.3f} "
                f"KA={rec['KA']:.3f}"
            )
            print()

    if cli.full:
        for split, ids in [("train_all", train_ids), ("val_all", val_ids)]:
            ds = V10ChartDataset(ids, **v10_dataset_kwargs(cfg, "mmap"))
            m = eval_v10_dataset(
                model, ds, dev, class_set=cfg.class_set, batch_size=256
            )
            print(
                f"{split} songs={len(ids)} chunks={len(ds)}  {format_metrics(m)}"
            )


if __name__ == "__main__":
    main()
