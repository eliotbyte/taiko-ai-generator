#!/usr/bin/env python3
"""v0.4 AR transformer: event tokens + audio cross-attn."""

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
    DEFAULT_MAX_VRAM_GB,
    DEFAULT_NUM_WORKERS,
    V01_STAGE,
    V04_D_MODEL,
    V04_MAX_SEQ_LEN,
)
from train.eval_golden import eval_golden_inference  # noqa: E402
from train.loader_util import log_loader_plan  # noqa: E402
from train.songs import load_golden_ids, load_holdout_ids, select_m3_songs  # noqa: E402
from train.v04_dataset import ARSongDataset  # noqa: E402
from train.v04_model import ARChartModel, ar_ce_loss  # noqa: E402

OUT_DIR = _ROOT / "workspace" / "train" / "outputs" / "v04"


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


def collate_ar(batch: list[dict]) -> dict[str, torch.Tensor]:
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def train_epoch(
    model: ARChartModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: GradScaler | None,
    device: torch.device,
    *,
    max_vram_gb: float,
    use_grammar: bool,
) -> dict[str, float]:
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        valid = batch["token_loss_mask"] > 0
        if valid.sum() == 0:
            continue
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with autocast():
                out = model(
                    token_in=batch["token_in"],
                    token_pad_mask=valid.float(),
                    slot_mel=batch["slot_mel"],
                    slot_onset=batch["slot_onset"],
                    slot_beat_idx=batch["slot_beat_idx"],
                    audio_mask=batch["audio_mask"],
                    apply_grammar=use_grammar,
                )
                loss = ar_ce_loss(out["logits"], batch["token_out"], batch["token_loss_mask"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(
                token_in=batch["token_in"],
                token_pad_mask=valid.float(),
                slot_mel=batch["slot_mel"],
                slot_onset=batch["slot_onset"],
                slot_beat_idx=batch["slot_beat_idx"],
                audio_mask=batch["audio_mask"],
                apply_grammar=use_grammar,
            )
            loss = ar_ce_loss(out["logits"], batch["token_out"], batch["token_loss_mask"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        total += float(loss.item())
        n += 1
        if device.type == "cuda" and vram_gb() > max_vram_gb:
            raise RuntimeError(f"VRAM {vram_gb():.2f}GB > cap {max_vram_gb:.1f}GB")
    return {"loss": total / max(n, 1)}


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description="v0.4 AR chart transformer")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-vram-gb", type=float, default=DEFAULT_MAX_VRAM_GB)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--grammar-train", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--storage", choices=("mmap", "ram"), default="mmap")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device.type == "cuda":
        setup_cuda(args.max_vram_gb)
    else:
        args.amp = False

    golden_ids = sorted(load_golden_ids())
    log(
        f"v0.4 AR transformer d={V04_D_MODEL} seq={V04_MAX_SEQ_LEN} "
        f"holdout={len(load_holdout_ids())} golden={len(golden_ids)}"
    )

    train_ids = select_m3_songs(split="train")
    val_ids = select_m3_songs(split="val")

    t0 = time.time()
    log("building train songs…")
    train_ds = ARSongDataset(train_ids, storage=args.storage)
    log("building val songs…")
    val_ds = ARSongDataset(val_ids, storage=args.storage)
    log(f"songs train={len(train_ds)} val={len(val_ds)} build={time.time() - t0:.0f}s")
    log(log_loader_plan(batch_size=args.batch_size, num_workers=args.num_workers, storage=args.storage))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_ar,
        persistent_workers=args.num_workers > 0,
    )

    model = ARChartModel().to(device)
    log(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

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
            model,
            train_loader,
            opt,
            scaler,
            device,
            max_vram_gb=args.max_vram_gb,
            use_grammar=args.grammar_train,
        )
        sched.step()

        golden_f1 = 0.0
        comp_bad = 0
        do_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs

        if do_eval:
            log(f"golden AR decode ep {epoch}…")
            from inference.pipeline_v04 import ARChartInference  # noqa: E402

            infer = ARChartInference.from_model(model, device=str(device))
            g = eval_golden_inference(infer, difficulty=V01_STAGE)
            golden_f1 = g["golden_f1"]
            comp_bad = g["composition_bad"]
            if golden_f1 > best_golden:
                best_golden = golden_f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        row = {
            "epoch": epoch,
            **tr,
            "golden_f1": golden_f1,
            "composition_bad": comp_bad,
            "peak_vram_gb": vram_gb(),
        }
        history.append(row)

        if do_eval:
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} golden_f1={golden_f1:.3f} "
                f"comp_bad={comp_bad}/10 vram={row['peak_vram_gb']:.2f}GB"
            )
        elif epoch % 5 == 0:
            log(f"ep {epoch:3d} loss={tr['loss']:.4f}")

    if best_state:
        model.load_state_dict(best_state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / "v04_ar.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_type": "ARChartModel",
            "vocab_size": model.vocab_size,
            "max_seq_len": model.max_seq_len,
            "max_audio_slots": model.max_audio_slots,
            "best_golden_f1": best_golden,
            "epochs": len(history),
        },
        ckpt,
    )
    report = {
        "experiment": "v0.4_ar",
        "best_golden_f1": best_golden,
        "golden_ids": golden_ids,
        "history": history,
    }
    (args.out_dir / "v04_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    log(f"best_golden_f1={best_golden:.3f} ckpt={ckpt}")


if __name__ == "__main__":
    main()
