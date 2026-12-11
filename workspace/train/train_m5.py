#!/usr/bin/env python3
"""M5: M3 training + anti-sustain class weights + golden inference F1 early stop."""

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
    STAGE_TO_IDX,
    STAGES,
)
from train.dataset import ChartChunkDataset, load_unified_index  # noqa: E402
from train.eval import eval_dataset_slot_acc, eval_onset_f1_from_dataset  # noqa: E402
from train.eval_golden import eval_golden_from_model  # noqa: E402
from train.loader_util import log_loader_plan, make_train_loader  # noqa: E402
from train.loss import cascade_loss  # noqa: E402
from train.model import CascadeGridModel  # noqa: E402
from train.scheduled import apply_scheduled_sampling  # noqa: E402
from train.songs import (  # noqa: E402
    load_golden_ids,
    load_holdout_ids,
    select_m3_songs,
)

OUT_DIR = _ROOT / "workspace" / "train" / "outputs" / "m5"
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
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = True
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    log(f"GPU {props.name} total={total_gb:.1f}GB cap={max_vram_gb:.1f}GB")


def vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**3)


def load_init_weights(model: CascadeGridModel, path: Path) -> None:
    if not path.is_file():
        log(f"no init checkpoint at {path}, training from scratch")
        return
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    current = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for key, val in state.items():
        if key not in current:
            continue
        if current[key].shape != val.shape:
            skipped.append(key)
            continue
        compatible[key] = val
    model.load_state_dict(compatible, strict=False)
    if skipped:
        log(f"init skipped shape mismatch ({len(skipped)}): e.g. {skipped[:3]}")
    log(f"loaded init weights from {path} ({len(compatible)} tensors)")


def ss_prob(epoch: int, epochs: int, target: float, warmup: int) -> float:
    if epoch <= warmup:
        return 0.0
    t = (epoch - warmup) / max(epochs - warmup, 1)
    return target * min(1.0, t)


def train_epoch(
    model: CascadeGridModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: GradScaler | None,
    note_weights: torch.Tensor,
    device: torch.device,
    *,
    max_vram_gb: float,
    scheduled_sampling: float,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "l_note": 0.0}
    n = 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        batch = apply_scheduled_sampling(model, batch, prob=scheduled_sampling)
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
                f"VRAM {vram_gb():.2f}GB > cap {max_vram_gb:.1f}GB — lower --batch-size"
            )
    return {k: v / max(n, 1) for k, v in totals.items()}


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description="M5 cascade training (golden F1 early stop)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-vram-gb", type=float, default=DEFAULT_MAX_VRAM_GB)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument(
        "--storage",
        choices=("mmap", "ram"),
        default="mmap",
        help="mmap=low RAM + parallel workers; ram=load all chunks into memory",
    )
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--golden-every", type=int, default=5)
    ap.add_argument("--target-golden-f1", type=float, default=0.35)
    ap.add_argument("--ss-prob", type=float, default=0.35)
    ap.add_argument("--ss-warmup", type=int, default=8)
    ap.add_argument("--init", type=Path, default=M3_CKPT)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--no-context-filter", action="store_true")
    ap.add_argument("--skip-golden", action="store_true")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device.type == "cuda":
        setup_cuda(args.max_vram_gb)
        if args.amp:
            log("AMP enabled")
    else:
        args.amp = False
        log("CUDA unavailable — CPU fallback (very slow)")

    holdout = load_holdout_ids()
    golden_ids = sorted(load_golden_ids())
    log(f"holdout_excluded={len(holdout)} golden_eval={len(golden_ids)}")

    train_ids = select_m3_songs(
        split="train", require_context=not args.no_context_filter
    )
    val_ids = select_m3_songs(split="val", require_context=not args.no_context_filter)
    log(f"train_songs={len(train_ids)} val_songs={len(val_ids)} stages={STAGES}")

    t0 = time.time()
    log("building train dataset (may take 20-40 min)…")
    train_ds = ChartChunkDataset(train_ids, stages=STAGES, storage=args.storage)
    log("building val dataset…")
    val_ds = ChartChunkDataset(val_ids, stages=STAGES, storage=args.storage)
    log(
        f"chunks train={len(train_ds)} val={len(val_ds)} "
        f"build={time.time() - t0:.0f}s"
    )
    unified = load_unified_index()
    log(f"note_class_weights={train_ds.note_class_weights.tolist()}")

    log(log_loader_plan(batch_size=args.batch_size, num_workers=args.num_workers, storage=args.storage))
    train_loader = make_train_loader(
        train_ds,
        batch_size=args.batch_size,
        device=device,
        num_workers=args.num_workers,
    )

    model = CascadeGridModel().to(device)
    load_init_weights(model, args.init)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"params={n_params / 1e6:.2f}M batch={args.batch_size}")

    note_weights = train_ds.note_class_weights.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler() if args.amp and device.type == "cuda" else None

    best_golden_f1 = 0.0
    best_state: dict | None = None
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        p_ss = ss_prob(epoch, args.epochs, args.ss_prob, args.ss_warmup)
        tr = train_epoch(
            model,
            train_loader,
            opt,
            scaler,
            note_weights,
            device,
            max_vram_gb=args.max_vram_gb,
            scheduled_sampling=p_ss,
        )
        sched.step()

        normal_f1 = 0.0
        slot_acc = 0.0
        golden_f1 = 0.0
        golden_comp_bad = 0
        do_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs
        do_golden = (
            not args.skip_golden
            and golden_ids
            and (
                epoch == 1
                or epoch % args.golden_every == 0
                or epoch == args.epochs
            )
        )

        if do_eval:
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

        if do_golden:
            log(f"golden inference eval ep {epoch}…")
            g_report = eval_golden_from_model(
                model, device, difficulty="Normal", unified=unified
            )
            golden_f1 = g_report["golden_f1"]
            golden_comp_bad = g_report["composition_bad"]
            if golden_f1 > best_golden_f1:
                best_golden_f1 = golden_f1
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

        row = {
            "epoch": epoch,
            **tr,
            "ss_prob": p_ss,
            "val_slot_acc_normal": slot_acc,
            "val_onset_f1_normal": normal_f1,
            "golden_f1_normal": golden_f1,
            "golden_comp_bad": golden_comp_bad,
            "peak_vram_gb": vram_gb(),
        }
        history.append(row)

        if do_eval or do_golden:
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} ss={p_ss:.2f} "
                f"val_slot={slot_acc:.3f} val_f1={normal_f1:.3f} "
                f"golden_f1={golden_f1:.3f} comp_bad={golden_comp_bad}/10 "
                f"vram={row['peak_vram_gb']:.2f}GB"
            )
        elif epoch % 5 == 0:
            log(f"ep {epoch:3d} loss={tr['loss']:.4f} ss={p_ss:.2f}")

        if golden_f1 >= args.target_golden_f1:
            log(f"target golden F1 {args.target_golden_f1:.2f} reached ep {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    elif do_eval and normal_f1 > 0:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_golden_f1 = golden_f1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / "m5_cascade.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "train_songs": len(train_ids),
            "val_songs": len(val_ids),
            "best_golden_f1": best_golden_f1,
            "epochs": len(history),
            "stages": list(STAGES),
        },
        ckpt,
    )

    final_val = eval_onset_f1_from_dataset(
        model, val_ds, unified, difficulty="Normal", device=device, batch_size=args.batch_size
    )
    final_golden = None
    if golden_ids and not args.skip_golden:
        final_golden = eval_golden_from_model(
            model, device, difficulty="Normal", unified=unified
        )

    report = {
        "best_golden_f1_normal": best_golden_f1,
        "final_val_onset_f1_normal": final_val["macro_f1"],
        "final_golden_f1_normal": final_golden["golden_f1"] if final_golden else None,
        "final_golden_composition_bad": final_golden["composition_bad"] if final_golden else None,
        "golden_ids": golden_ids,
        "train_songs": len(train_ids),
        "val_songs": len(val_ids),
        "epochs": len(history),
        "note_class_weights": train_ds.note_class_weights.tolist(),
        "device": str(device),
        "batch_size": args.batch_size,
        "peak_vram_gb": max(h.get("peak_vram_gb", 0) for h in history),
        "history": history,
    }
    report_path = args.out_dir / "m5_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"best_golden_f1={best_golden_f1:.3f} final_val_f1={final_val['macro_f1']:.3f}")
    log(f"ckpt={ckpt} report={report_path}")


if __name__ == "__main__":
    main()
