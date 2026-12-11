#!/usr/bin/env python3
"""v0.8 frame-sync AR: split onset + Don/Ka type heads + deploy gate."""

from __future__ import annotations

import argparse
import json
import math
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
    V04_MAX_AUDIO_SLOTS,
)
from train.chart_boredom import boredom_gate  # noqa: E402
from train.eval_golden import eval_golden_inference  # noqa: E402
from train.loader_util import log_loader_plan  # noqa: E402
from train.songs import load_golden_ids, load_holdout_ids, select_m3_songs  # noqa: E402
from train.v05_dataset import load_difficulty_scores  # noqa: E402
from train.v07_dataset import V07SlotARSongDataset  # noqa: E402
from train.v08_model import V08SlotARModel, v08_loss  # noqa: E402

OUT_DIR = _ROOT / "workspace" / "train" / "outputs" / "v08"
DEFAULT_DIFF_PATH = _ROOT / "workspace" / "train" / "outputs" / "v05" / "difficulty_normal.json"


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


def save_ckpt(
    path: Path,
    model: V08SlotARModel,
    *,
    best_deploy_score: float,
    epoch: int,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "model_type": "V08SlotARModel",
        "vocab_size": model.vocab_size,
        "max_audio_slots": model.max_slots,
        "hit_threshold": model.hit_threshold,
        "best_deploy_score": best_deploy_score,
        "epoch": epoch,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def deploy_score(golden: dict) -> float:
    """F1 gated by Ka ratio, motif diversity, note density, and boredom."""
    f1 = float(golden.get("golden_f1", 0.0))
    pat = golden.get("pattern") or {}
    bore = golden.get("boredom") or {}
    ka = float(pat.get("ka_ratio", 0.0))
    top = float(pat.get("top_bar_pct", 1.0))
    don = int(pat.get("don", 0))
    ka_n = int(pat.get("ka", 0))
    n_notes = don + ka_n
    boredom = float(bore.get("boredom_score", 0.5))

    score = f1 * boredom_gate(boredom)
    if ka < 0.15:
        score *= 0.5
    elif ka > 0.65:
        score *= 0.85
    if top > 0.70:
        score *= 0.65
    elif top > 0.50:
        score *= 0.85
    if n_notes < 500:
        score *= 0.7
    elif n_notes > 8000:
        score *= 0.75
    return score


def format_boredom(bore: dict) -> str:
    return f"boredom={bore.get('boredom_score', 0):.2f} ka={bore.get('ka_ratio', 0):.2f}"


def format_pattern(pat: dict) -> str:
    return (
        f"ka={pat.get('ka_ratio', 0):.2f} "
        f"bars={pat.get('unique_bars', 0)}/{pat.get('n_bars', 0)} "
        f"top={pat.get('top_bar_pct', 0):.0%}"
    )


def train_epoch(
    model: V08SlotARModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: GradScaler | None,
    device: torch.device,
    *,
    max_vram_gb: float,
    grad_clip: float,
    ka_weight: float,
    ka_mass_weight: float,
    density_weight: float,
) -> dict[str, float]:
    model.train()
    total = 0.0
    n = 0
    skipped = 0
    n_batches = len(loader)
    t_batch = time.time()
    for bi, batch in enumerate(loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        valid = batch["token_loss_mask"] > 0
        if valid.sum() == 0:
            continue
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with autocast():
                out = model(
                    token_in=batch["token_in"],
                    slot_mel=batch["slot_mel"],
                    slot_onset=batch["slot_onset"],
                    slot_beat_idx=batch["slot_beat_idx"],
                    audio_mask=batch["audio_mask"],
                    difficulty=batch["difficulty"],
                )
                loss = v08_loss(
                    out["onset_logits"],
                    out["type_logits"],
                    batch["token_out"],
                    batch["token_loss_mask"],
                    ka_weight=ka_weight,
                    ka_mass_weight=ka_mass_weight,
                    density_weight=density_weight,
                )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                skipped += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(
                token_in=batch["token_in"],
                slot_mel=batch["slot_mel"],
                slot_onset=batch["slot_onset"],
                slot_beat_idx=batch["slot_beat_idx"],
                audio_mask=batch["audio_mask"],
                difficulty=batch["difficulty"],
            )
            loss = v08_loss(
                out["onset_logits"],
                out["type_logits"],
                batch["token_out"],
                batch["token_loss_mask"],
                ka_weight=ka_weight,
                ka_mass_weight=ka_mass_weight,
                density_weight=density_weight,
            )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                skipped += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        total += loss_val
        n += 1
        if bi > 0 and bi % 100 == 0:
            elapsed = time.time() - t_batch
            log(f"  batch {bi}/{n_batches} loss={loss_val:.3f} ({elapsed:.0f}s/100b)")
            t_batch = time.time()
        if device.type == "cuda" and vram_gb() > max_vram_gb:
            raise RuntimeError(f"VRAM {vram_gb():.2f}GB > cap {max_vram_gb:.1f}GB")

    avg = total / max(n, 1)
    if n == 0:
        avg = float("nan")
    return {"loss": avg, "skipped_batches": float(skipped), "trained_batches": float(n)}


def sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description="v0.8 split-head slot AR (onset + DON/KA)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--max-vram-gb", type=float, default=DEFAULT_MAX_VRAM_GB)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--storage", choices=("mmap", "ram"), default="mmap")
    ap.add_argument("--difficulty-path", type=Path, default=DEFAULT_DIFF_PATH)
    ap.add_argument(
        "--exclude-sustain-chunks",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--ka-weight", type=float, default=3.0)
    ap.add_argument("--ka-mass-weight", type=float, default=1.0)
    ap.add_argument("--density-weight", type=float, default=0.3)
    ap.add_argument("--hit-threshold", type=float, default=0.45)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--save-every-epoch", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    device = pick_device(args.device)
    if device.type == "cuda":
        setup_cuda(args.max_vram_gb)
    else:
        args.amp = False

    golden_ids = sorted(load_golden_ids())
    diff_scores = load_difficulty_scores(args.difficulty_path)
    log(
        f"v0.8 split-head d={V04_D_MODEL} slots={V04_MAX_AUDIO_SLOTS} lr={args.lr} amp={args.amp} "
        f"ka_w={args.ka_weight} ka_mass={args.ka_mass_weight} density={args.density_weight} "
        f"hit={args.hit_threshold} holdout={len(load_holdout_ids())} golden={len(golden_ids)}"
    )

    train_ids = select_m3_songs(split="train")
    val_ids = select_m3_songs(split="val")

    t0 = time.time()
    log("building train songs…")
    train_ds = V07SlotARSongDataset(
        train_ids,
        storage=args.storage,
        difficulty_path=args.difficulty_path,
        exclude_sustain_chunks=args.exclude_sustain_chunks,
    )
    log("building val songs…")
    val_ds = V07SlotARSongDataset(
        val_ids,
        storage=args.storage,
        difficulty_path=args.difficulty_path,
        exclude_sustain_chunks=args.exclude_sustain_chunks,
    )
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

    model = V08SlotARModel(hit_threshold=args.hit_threshold).to(device)
    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        if "hit_threshold" in ckpt:
            model.hit_threshold = float(ckpt["hit_threshold"])
        log(f"resumed weights from {args.resume}")
    log(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler() if args.amp and device.type == "cuda" else None

    best_score = 0.0
    best_golden_f1 = 0.0
    best_epoch = 0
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
            grad_clip=args.grad_clip,
            ka_weight=args.ka_weight,
            ka_mass_weight=args.ka_mass_weight,
            density_weight=args.density_weight,
        )
        sched.step()

        golden_f1 = 0.0
        comp_bad = 0
        pattern: dict = {}
        boredom: dict = {}
        deploy = 0.0
        do_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs
        loss_ok = math.isfinite(tr["loss"]) and tr["trained_batches"] > 0

        if do_eval and loss_ok:
            log(f"golden split-head decode ep {epoch}…")
            from inference.pipeline_v08 import V08SlotARChartInference  # noqa: E402

            infer = V08SlotARChartInference.from_model(model, device=str(device))
            g = eval_golden_inference(
                infer,
                difficulty=V01_STAGE,
                difficulty_scores=diff_scores,
            )
            golden_f1 = g["golden_f1"]
            comp_bad = g["composition_bad"]
            pattern = g.get("pattern", {})
            boredom = g.get("boredom", {})
            deploy = deploy_score(g)

            if deploy > best_score + 1e-6:
                best_score = deploy
                best_golden_f1 = golden_f1
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                save_ckpt(
                    args.out_dir / "v08_best.pt",
                    model,
                    best_deploy_score=best_score,
                    epoch=epoch,
                    extra={"best_golden_f1": best_golden_f1},
                )
                log(f"  new best deploy={best_score:.3f} golden_f1={golden_f1:.3f} @ ep{epoch}")

        row = {
            "epoch": epoch,
            **tr,
            "golden_f1": golden_f1,
            "deploy_score": deploy,
            "composition_bad": comp_bad,
            "pattern": pattern,
            "boredom": boredom,
            "peak_vram_gb": vram_gb(),
            "is_best": epoch == best_epoch and best_state is not None,
        }
        history.append(row)

        if args.save_every_epoch and loss_ok:
            save_ckpt(
                args.out_dir / f"v08_ep{epoch:02d}.pt",
                model,
                best_deploy_score=best_score,
                epoch=epoch,
            )

        if do_eval:
            pat_s = format_pattern(pattern) if pattern else "ka=—"
            bore_s = format_boredom(boredom) if boredom else "boredom=—"
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} "
                f"golden_f1={golden_f1:.3f} deploy={deploy:.3f} {pat_s} {bore_s} "
                f"comp_bad={comp_bad}/10 vram={row['peak_vram_gb']:.2f}GB"
            )
        elif epoch % 5 == 0:
            log(f"ep {epoch:3d} loss={tr['loss']:.4f} skip={int(tr['skipped_batches'])}")

        if not loss_ok:
            log(f"ep {epoch:3d} UNSTABLE loss={tr['loss']} — keep best @ ep{best_epoch}")

    if best_state:
        model.load_state_dict(best_state)
    elif history and not math.isfinite(history[-1]["loss"]):
        log("WARNING: no stable checkpoint saved")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = args.out_dir / "v08_slot_ar.pt"
    if best_state or math.isfinite(history[-1]["loss"] if history else 0.0):
        save_ckpt(
            final_ckpt,
            model,
            best_deploy_score=best_score,
            epoch=best_epoch or len(history),
            extra={"best_golden_f1": best_golden_f1},
        )

    report = {
        "experiment": "v0.8_split_head_slot_ar",
        "best_deploy_score": best_score,
        "best_golden_f1": best_golden_f1,
        "best_epoch": best_epoch,
        "golden_ids": golden_ids,
        "history": history,
        "difficulty_path": str(args.difficulty_path),
        "exclude_sustain_chunks": bool(args.exclude_sustain_chunks),
        "amp": bool(args.amp),
        "lr": args.lr,
        "ka_weight": args.ka_weight,
        "ka_mass_weight": args.ka_mass_weight,
        "density_weight": args.density_weight,
        "hit_threshold": args.hit_threshold,
        "resume": str(args.resume) if args.resume else None,
    }
    (args.out_dir / "v08_report.json").write_text(
        json.dumps(sanitize_json(report), indent=2), encoding="utf-8"
    )
    log(f"best deploy={best_score:.3f} golden_f1={best_golden_f1:.3f} @ ep{best_epoch} ckpt={final_ckpt}")


if __name__ == "__main__":
    main()
