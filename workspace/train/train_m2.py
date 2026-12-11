#!/usr/bin/env python3
"""M2: 50-song cascade training (Easy + Normal) with GPU memory guard."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[2]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_VRAM_GB,
    STAGE_TO_IDX,
)
from train.dataset import ChartChunkDataset, load_unified_index  # noqa: E402
from train.eval import (  # noqa: E402
    eval_dataset_slot_acc,
    eval_onset_f1_from_dataset,
)
from train.loss import cascade_loss  # noqa: E402
from train.model import CascadeGridModel  # noqa: E402
from train.songs import select_m2_songs  # noqa: E402

OUT_DIR = _ROOT / "workspace" / "train" / "outputs" / "m2"


def log(msg: str) -> None:
    print(msg, flush=True)


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def setup_cuda(max_vram_gb: float) -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = True
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    print(f"GPU {props.name} total={total_gb:.1f}GB cap={max_vram_gb:.1f}GB", flush=True)


def vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**3)


def train_epoch(
    model: CascadeGridModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: GradScaler | None,
    note_weights: torch.Tensor,
    device: torch.device,
    *,
    max_vram_gb: float,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "l_note": 0.0}
    n = 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with autocast():
                out = model(batch)
                loss, st = cascade_loss(out, batch, note_weights)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(batch)
            loss, st = cascade_loss(out, batch, note_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        totals["loss"] += st["loss"]
        totals["l_note"] += st["l_note"]
        n += 1
        if device.type == "cuda" and vram_gb() > max_vram_gb:
            raise RuntimeError(
                f"VRAM {vram_gb():.2f}GB exceeded cap {max_vram_gb:.1f}GB — "
                "lower --batch-size"
            )
    return {k: v / max(n, 1) for k, v in totals.items()}


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description="M2 cascade training")
    ap.add_argument("--max-songs", type=int, default=50)
    ap.add_argument("--val-songs", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-vram-gb", type=float, default=DEFAULT_MAX_VRAM_GB)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5, help="validate every N epochs")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--target-f1", type=float, default=0.35)
    args = ap.parse_args()

    device = pick_device(args.device)
    if device.type == "cuda":
        setup_cuda(args.max_vram_gb)
        if args.amp:
            log("AMP enabled")
    else:
        args.amp = False
        log("CUDA unavailable — CPU fallback (slow)")

    train_ids = select_m2_songs(split="train", limit=args.max_songs)
    val_ids = select_m2_songs(split="val", limit=args.val_songs)
    log(f"train_songs={len(train_ids)} val_songs={len(val_ids)}")

    t0 = time.time()
    train_ds = ChartChunkDataset(train_ids)
    val_ds = ChartChunkDataset(val_ids)
    log(
        f"chunks train={len(train_ds)} val={len(val_ds)} "
        f"build={time.time() - t0:.1f}s"
    )
    unified = load_unified_index()

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, args.num_workers // 2),
        pin_memory=pin,
    )

    model = CascadeGridModel().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"params={n_params / 1e6:.2f}M batch={args.batch_size}")

    note_weights = train_ds.note_class_weights.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler() if args.amp and device.type == "cuda" else None

    best_f1 = 0.0
    best_state: dict | None = None
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tr = train_epoch(
            model,
            train_loader,
            opt,
            scaler,
            note_weights,
            device,
            max_vram_gb=args.max_vram_gb,
        )
        sched.step()

        normal_f1 = best_f1
        slot_acc = 0.0
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            slot_acc = eval_dataset_slot_acc(
                model,
                val_ds,
                device,
                stage=STAGE_TO_IDX["Normal"],
                batch_size=args.batch_size,
            )
            f1_report = eval_onset_f1_from_dataset(
                model,
                val_ds,
                unified,
                difficulty="Normal",
                device=device,
                batch_size=args.batch_size,
            )
            normal_f1 = f1_report["macro_f1"]

        row = {
            "epoch": epoch,
            **tr,
            "val_slot_acc_normal": slot_acc,
            "val_onset_f1_normal": normal_f1,
            "peak_vram_gb": vram_gb(),
        }
        history.append(row)

        if normal_f1 > best_f1:
            best_f1 = normal_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} "
                f"val_slot={slot_acc:.3f} val_f1={normal_f1:.3f} "
                f"vram={row['peak_vram_gb']:.2f}GB"
            )
        elif epoch % 5 == 0:
            log(f"ep {epoch:3d} loss={tr['loss']:.4f} vram={row['peak_vram_gb']:.2f}GB")

        if normal_f1 >= args.target_f1:
            log(f"target F1 {args.target_f1:.2f} reached ep {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / "m2_cascade.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "train_ids": train_ids,
            "val_ids": val_ids,
            "best_f1": best_f1,
            "epochs": len(history),
        },
        ckpt,
    )

    final_f1 = eval_onset_f1_from_dataset(
        model, val_ds, unified, difficulty="Normal", device=device, batch_size=args.batch_size
    )
    report = {
        "best_val_onset_f1_normal": best_f1,
        "final_val_onset_f1_normal": final_f1["macro_f1"],
        "train_songs": len(train_ids),
        "val_songs": len(val_ids),
        "epochs": len(history),
        "device": str(device),
        "batch_size": args.batch_size,
        "peak_vram_gb": max(h.get("peak_vram_gb", 0) for h in history),
        "history": history,
    }
    report_path = args.out_dir / "m2_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log(f"best_f1={best_f1:.3f} ckpt={ckpt} report={report_path}")


if __name__ == "__main__":
    main()
