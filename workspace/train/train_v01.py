#!/usr/bin/env python3
"""v0.1 grid experiment: Normal-only REST/DON/KA, golden F1 gate."""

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
    DEFAULT_NUM_WORKERS,
    N_V01_CLASSES,
    STAGE_TO_IDX,
    V01_STAGE,
)
from train.eval import eval_dataset_slot_acc  # noqa: E402
from train.eval_golden import eval_golden_from_model  # noqa: E402
from train.loader_util import log_loader_plan, make_train_loader  # noqa: E402
from train.loss import cascade_loss  # noqa: E402
from train.model import CascadeGridModel  # noqa: E402
from train.songs import load_golden_ids, load_holdout_ids, select_m3_songs  # noqa: E402
from train.v01_dataset import V01ChartDataset  # noqa: E402

OUT_DIR = _ROOT / "workspace" / "train" / "outputs" / "v01"
M3_CKPT = _ROOT / "workspace" / "train" / "outputs" / "m3" / "m3_cascade.pt"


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
    props = torch.cuda.get_device_properties(0)
    log(f"GPU {props.name} total={props.total_memory / 1e9:.1f}GB cap={max_vram_gb:.1f}GB")


def vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**3)


def load_trunk_from_m3(model: CascadeGridModel, path: Path) -> None:
    if not path.is_file():
        log(f"no init at {path}, training from scratch")
        return
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    skip = {"note_head.weight", "note_head.bias", "cond_type_embed.weight"}
    compatible = {
        k: v for k, v in state.items() if k in model.state_dict() and k not in skip
        and model.state_dict()[k].shape == v.shape
    }
    model.load_state_dict(compatible, strict=False)
    log(f"init trunk from {path} ({len(compatible)} tensors, note_head fresh)")


def train_epoch(
    model: CascadeGridModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: GradScaler | None,
    note_weights: torch.Tensor,
    device: torch.device,
    *,
    max_vram_gb: float,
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
                loss, st = cascade_loss(
                    out, batch, note_weights, lambda_gogo=0.0, lambda_scroll=0.0
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(batch)
            loss, st = cascade_loss(
                out, batch, note_weights, lambda_gogo=0.0, lambda_scroll=0.0
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        totals["loss"] += st["loss"]
        totals["l_note"] += st["l_note"]
        n += 1
        if device.type == "cuda" and vram_gb() > max_vram_gb:
            raise RuntimeError(f"VRAM {vram_gb():.2f}GB > cap {max_vram_gb:.1f}GB")
    return {k: v / max(n, 1) for k, v in totals.items()}


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description="v0.1 Normal don/ka grid experiment")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-vram-gb", type=float, default=DEFAULT_MAX_VRAM_GB)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--target-golden-f1", type=float, default=0.35)
    ap.add_argument("--init", type=Path, default=M3_CKPT)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--storage", choices=("mmap", "ram"), default="mmap")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device.type == "cuda":
        setup_cuda(args.max_vram_gb)
    else:
        args.amp = False

    holdout = load_holdout_ids()
    golden_ids = sorted(load_golden_ids())
    log(f"v0.1 Normal-only REST/DON/KA  holdout={len(holdout)} golden={len(golden_ids)}")

    train_ids = select_m3_songs(split="train")
    val_ids = select_m3_songs(split="val")

    t0 = time.time()
    log("building train dataset (Normal-only cache)…")
    train_ds = V01ChartDataset(train_ids, storage=args.storage)
    log("building val dataset…")
    val_ds = V01ChartDataset(val_ids, storage=args.storage)
    log(
        f"chunks train={len(train_ds)} val={len(val_ds)} "
        f"build={time.time() - t0:.0f}s"
    )
    log(f"v01_weights={train_ds.note_class_weights.tolist()}")
    log(log_loader_plan(batch_size=args.batch_size, num_workers=args.num_workers, storage=args.storage))

    train_loader = make_train_loader(
        train_ds, batch_size=args.batch_size, device=device, num_workers=args.num_workers
    )

    model = CascadeGridModel(
        n_note_classes=N_V01_CLASSES, use_cascade=False
    ).to(device)
    load_trunk_from_m3(model, args.init)
    log(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    note_weights = train_ds.note_class_weights.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler() if args.amp and device.type == "cuda" else None

    best_golden = 0.0
    best_state: dict | None = None
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tr = train_epoch(
            model, train_loader, opt, scaler, note_weights, device,
            max_vram_gb=args.max_vram_gb,
        )
        sched.step()

        slot_acc = 0.0
        golden_f1 = 0.0
        comp_bad = 0
        do_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs

        if do_eval:
            slot_acc = eval_dataset_slot_acc(
                model, val_ds, device,
                stage=STAGE_TO_IDX[V01_STAGE],
                batch_size=min(args.batch_size, 256),
            )
            log(f"golden inference eval ep {epoch}…")
            g = eval_golden_from_model(model, device, difficulty=V01_STAGE)
            golden_f1 = g["golden_f1"]
            comp_bad = g["composition_bad"]
            if golden_f1 > best_golden:
                best_golden = golden_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        row = {
            "epoch": epoch,
            **tr,
            "val_slot_acc": slot_acc,
            "golden_f1": golden_f1,
            "composition_bad": comp_bad,
            "peak_vram_gb": vram_gb(),
        }
        history.append(row)

        if do_eval:
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} val_slot={slot_acc:.3f} "
                f"golden_f1={golden_f1:.3f} comp_bad={comp_bad}/10 vram={row['peak_vram_gb']:.2f}GB"
            )
        elif epoch % 5 == 0:
            log(f"ep {epoch:3d} loss={tr['loss']:.4f}")

        if golden_f1 >= args.target_golden_f1:
            log(f"target golden F1 {args.target_golden_f1:.2f} reached")
            break

    if best_state:
        model.load_state_dict(best_state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / "v01_grid.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "n_note_classes": N_V01_CLASSES,
            "use_cascade": False,
            "best_golden_f1": best_golden,
            "epochs": len(history),
            "stage": V01_STAGE,
        },
        ckpt,
    )
    report = {
        "experiment": "v0.1_grid",
        "classes": ["REST", "DON", "KA"],
        "stage": V01_STAGE,
        "best_golden_f1": best_golden,
        "golden_ids": golden_ids,
        "note_class_weights": train_ds.note_class_weights.tolist(),
        "history": history,
    }
    (args.out_dir / "v01_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    log(f"best_golden_f1={best_golden:.3f} ckpt={ckpt}")


if __name__ == "__main__":
    main()
