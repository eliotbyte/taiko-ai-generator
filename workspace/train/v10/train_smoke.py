#!/usr/bin/env python3
"""P0 smoke: overfit v10 on one song (mel tower, v01 Normal)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import DEFAULT_SONG_ID, SLOTS_PER_CHUNK  # noqa: E402
from train.v10.config import ExperimentConfig  # noqa: E402
from train.v10.dataset import V10ChartDataset  # noqa: E402
from train.v10.model import TaikoSlotModelV10  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--song-id", default=DEFAULT_SONG_ID)
    p.add_argument("--audio-tower", choices=("mel", "mert"), default="mel")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-cross-layers", type=int, default=1)
    p.add_argument("--n-decoder-layers", type=int, default=4)
    p.add_argument("--time-bias", action="store_true")
    args = p.parse_args()

    cfg = ExperimentConfig(
        audio_tower=args.audio_tower,
        time_bias=args.time_bias,
        n_decoder_layers=args.n_decoder_layers,
        n_cross_layers=args.n_cross_layers,
        class_set="v01",
        stages=("Normal",),
        lr=args.lr,
        epochs=args.epochs,
        batch_size=64,
        out_dir=_ROOT / "workspace" / "train" / "outputs" / "v10" / "smoke",
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.out_dir / "config.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = V10ChartDataset(
        [args.song_id],
        class_set="v01",
        stages=("Normal",),
        audio_tower=args.audio_tower,
        mert_max_frames=cfg.mert_max_frames,
    )
    loader = DataLoader(ds, batch_size=min(cfg.batch_size, len(ds)), shuffle=True)
    weights = ds.note_class_weights.to(device)

    model = TaikoSlotModelV10(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    print(
        f"v10 smoke: chunks={len(ds)} tower={args.audio_tower} device={device}",
        flush=True,
    )
    for ep in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        n = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch)
            logits = out["note_logits"].reshape(-1, out["note_logits"].shape[-1])
            y = batch["note_labels"].reshape(-1)
            loss = F.cross_entropy(logits, y, weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            acc = (logits.argmax(-1) == y).float().mean().item()
            total_loss += loss.item()
            total_acc += acc
            n += 1
        if ep % 20 == 0 or ep == 1:
            print(
                f"epoch {ep:4d} loss={total_loss / n:.4f} acc={total_acc / n:.4f}",
                flush=True,
            )

    ckpt = cfg.out_dir / "smoke.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt)
    print(f"saved {ckpt}", flush=True)


if __name__ == "__main__":
    main()
