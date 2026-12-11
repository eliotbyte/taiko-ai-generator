#!/usr/bin/env python3
"""v0.5/v0.6 AR transformer: DON/KA tokens + difficulty conditioning."""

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
    V04_MAX_SEQ_LEN,
)
from train.eval_golden import eval_golden_inference  # noqa: E402
from train.loader_util import log_loader_plan  # noqa: E402
from train.songs import load_golden_ids, load_holdout_ids, select_m3_songs  # noqa: E402
from train.v05_dataset import V05DonKaARSongDataset, load_difficulty_scores  # noqa: E402
from train.v05_model import V05ARChartModel, ar_ce_loss, default_class_weights  # noqa: E402

OUT_DIR = _ROOT / "workspace" / "train" / "outputs" / "v05"
DEFAULT_DIFF_PATH = OUT_DIR / "difficulty_normal.json"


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
    model: V05ARChartModel,
    *,
    best_golden_f1: float,
    epoch: int,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "model_type": "V05ARChartModel",
        "vocab_size": model.vocab_size,
        "max_seq_len": model.max_seq_len,
        "max_audio_slots": model.max_audio_slots,
        "best_golden_f1": best_golden_f1,
        "epoch": epoch,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def teacher_prob(epoch: int, epochs: int, *, min_teacher: float) -> float:
    if epochs <= 1:
        return 1.0
    return max(min_teacher, 1.0 - (epoch - 1) / max(epochs - 1, 1))


def mix_scheduled_inputs(
    model: V05ARChartModel,
    batch: dict[str, torch.Tensor],
    *,
    p_teacher: float,
    use_grammar: bool,
) -> torch.Tensor:
    token_in_gt = batch["token_in"]
    if p_teacher >= 1.0:
        return token_in_gt

    valid = batch["token_loss_mask"] > 0
    with torch.no_grad():
        out = model(
            token_in=token_in_gt,
            token_pad_mask=valid.float(),
            slot_mel=batch["slot_mel"],
            slot_onset=batch["slot_onset"],
            slot_beat_idx=batch["slot_beat_idx"],
            audio_mask=batch["audio_mask"],
            difficulty=batch["difficulty"],
            apply_grammar=False,
        )
        pred_next = out["logits"].argmax(dim=-1)

    sample = torch.rand_like(token_in_gt, dtype=torch.float32) >= p_teacher
    sample[:, 0] = False
    mixed = token_in_gt.clone()
    mixed[:, 1:] = torch.where(sample[:, 1:], pred_next[:, :-1], token_in_gt[:, 1:])
    # keep PAD / non-loss positions on GT prefix
    mixed = torch.where(valid, mixed, token_in_gt)
    return mixed


def train_epoch(
    model: V05ARChartModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: GradScaler | None,
    device: torch.device,
    *,
    max_vram_gb: float,
    use_grammar: bool,
    grad_clip: float,
    skip_loss_above: float,
    p_teacher: float,
    class_weights: torch.Tensor | None,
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
        token_in = mix_scheduled_inputs(
            model,
            batch,
            p_teacher=p_teacher,
            use_grammar=use_grammar,
        )
        if scaler is not None:
            with autocast():
                out = model(
                    token_in=token_in,
                    token_pad_mask=valid.float(),
                    slot_mel=batch["slot_mel"],
                    slot_onset=batch["slot_onset"],
                    slot_beat_idx=batch["slot_beat_idx"],
                    audio_mask=batch["audio_mask"],
                    difficulty=batch["difficulty"],
                    apply_grammar=use_grammar,
                )
                loss = ar_ce_loss(
                    out["logits"],
                    batch["token_out"],
                    batch["token_loss_mask"],
                    class_weights=class_weights,
                )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                skipped += 1
                continue
            if skip_loss_above > 0 and loss_val > skip_loss_above:
                skipped += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(
                token_in=token_in,
                token_pad_mask=valid.float(),
                slot_mel=batch["slot_mel"],
                slot_onset=batch["slot_onset"],
                slot_beat_idx=batch["slot_beat_idx"],
                audio_mask=batch["audio_mask"],
                difficulty=batch["difficulty"],
                apply_grammar=use_grammar,
            )
            loss = ar_ce_loss(
                out["logits"],
                batch["token_out"],
                batch["token_loss_mask"],
                class_weights=class_weights,
            )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                skipped += 1
                continue
            if skip_loss_above > 0 and loss_val > skip_loss_above:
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
    return {"loss": avg, "skipped_batches": float(skipped), "trained_batches": float(n), "p_teacher": p_teacher}


def format_pattern(pat: dict) -> str:
    return (
        f"ka={pat.get('ka_ratio', 0):.2f} "
        f"bars={pat.get('unique_bars', 0)}/{pat.get('n_bars', 0)} "
        f"top={pat.get('top_bar_pct', 0):.0%}"
    )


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
    ap = argparse.ArgumentParser(description="v0.5/v0.6 difficulty-conditioned DON/KA AR")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument(
        "--skip-loss-above",
        type=float,
        default=0.0,
        help="skip batch if loss exceeds this (0=disabled; do not use on ep1)",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--max-vram-gb", type=float, default=DEFAULT_MAX_VRAM_GB)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--storage", choices=("mmap", "ram"), default="mmap")
    ap.add_argument("--difficulty-path", type=Path, default=DEFAULT_DIFF_PATH)
    ap.add_argument(
        "--exclude-sustain-chunks",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--grammar-train", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--scheduled-sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--min-teacher", type=float, default=0.1)
    ap.add_argument("--ka-weight", type=float, default=2.0)
    ap.add_argument("--resume", type=Path, default=None, help="load weights from ckpt")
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
        f"v0.6 phase2 d={V04_D_MODEL} seq={V04_MAX_SEQ_LEN} lr={args.lr} amp={args.amp} "
        f"grammar={args.grammar_train} sampling={args.scheduled_sampling} ka_w={args.ka_weight} "
        f"holdout={len(load_holdout_ids())} golden={len(golden_ids)}"
    )

    train_ids = select_m3_songs(split="train")
    val_ids = select_m3_songs(split="val")

    t0 = time.time()
    log("building train songs…")
    train_ds = V05DonKaARSongDataset(
        train_ids,
        storage=args.storage,
        difficulty_path=args.difficulty_path,
        exclude_sustain_chunks=args.exclude_sustain_chunks,
    )
    log("building val songs…")
    val_ds = V05DonKaARSongDataset(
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

    model = V05ARChartModel().to(device)
    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        log(f"resumed weights from {args.resume}")
    log(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    class_weights = default_class_weights(ka_weight=args.ka_weight, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler() if args.amp and device.type == "cuda" else None

    best_golden = 0.0
    best_epoch = 0
    best_state: dict | None = None
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        p_teacher = (
            teacher_prob(epoch, args.epochs, min_teacher=args.min_teacher)
            if args.scheduled_sampling
            else 1.0
        )
        tr = train_epoch(
            model,
            train_loader,
            opt,
            scaler,
            device,
            max_vram_gb=args.max_vram_gb,
            use_grammar=args.grammar_train,
            grad_clip=args.grad_clip,
            skip_loss_above=args.skip_loss_above,
            p_teacher=p_teacher,
            class_weights=class_weights,
        )
        sched.step()

        golden_f1 = 0.0
        comp_bad = 0
        pattern: dict = {}
        do_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs
        loss_ok = math.isfinite(tr["loss"]) and tr["trained_batches"] > 0

        if do_eval and loss_ok:
            log(f"golden AR decode ep {epoch}…")
            from inference.pipeline_v05 import V05ARChartInference  # noqa: E402

            infer = V05ARChartInference.from_model(model, device=str(device))
            g = eval_golden_inference(
                infer,
                difficulty=V01_STAGE,
                difficulty_scores=diff_scores,
            )
            golden_f1 = g["golden_f1"]
            comp_bad = g["composition_bad"]
            pattern = g.get("pattern", {})

            improve = golden_f1 > best_golden + 1e-6
            if improve and loss_ok:
                best_golden = golden_f1
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                save_ckpt(
                    args.out_dir / "v05_best.pt",
                    model,
                    best_golden_f1=best_golden,
                    epoch=epoch,
                )
                log(f"  new best golden_f1={best_golden:.3f} @ ep{epoch}")

        row = {
            "epoch": epoch,
            **tr,
            "golden_f1": golden_f1,
            "composition_bad": comp_bad,
            "pattern": pattern,
            "peak_vram_gb": vram_gb(),
            "is_best": epoch == best_epoch and best_state is not None,
        }
        history.append(row)

        if args.save_every_epoch and loss_ok:
            save_ckpt(
                args.out_dir / f"v05_ep{epoch:02d}.pt",
                model,
                best_golden_f1=best_golden,
                epoch=epoch,
            )

        if do_eval:
            pat_s = format_pattern(pattern) if pattern else "ka=—"
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} p_t={tr['p_teacher']:.2f} "
                f"skip={int(tr['skipped_batches'])} golden_f1={golden_f1:.3f} {pat_s} "
                f"comp_bad={comp_bad}/10 vram={row['peak_vram_gb']:.2f}GB"
            )
        elif epoch % 5 == 0:
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} skip={int(tr['skipped_batches'])}"
            )

        if not loss_ok:
            log(f"ep {epoch:3d} UNSTABLE loss={tr['loss']} — skip eval, keep best @ ep{best_epoch}")

    if best_state:
        model.load_state_dict(best_state)
    elif history and not math.isfinite(history[-1]["loss"]):
        log("WARNING: no stable checkpoint saved")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = args.out_dir / "v05_donka_ar.pt"
    if best_state or math.isfinite(history[-1]["loss"] if history else 0.0):
        save_ckpt(
            final_ckpt,
            model,
            best_golden_f1=best_golden,
            epoch=best_epoch or len(history),
        )

    report = {
        "experiment": "v0.6_phase2_sched_sampling",
        "best_golden_f1": best_golden,
        "best_epoch": best_epoch,
        "golden_ids": golden_ids,
        "history": history,
        "difficulty_path": str(args.difficulty_path),
        "exclude_sustain_chunks": bool(args.exclude_sustain_chunks),
        "amp": bool(args.amp),
        "lr": args.lr,
        "grad_clip": args.grad_clip,
        "grammar_train": bool(args.grammar_train),
        "scheduled_sampling": bool(args.scheduled_sampling),
        "min_teacher": args.min_teacher,
        "ka_weight": args.ka_weight,
        "resume": str(args.resume) if args.resume else None,
    }
    (args.out_dir / "v05_report.json").write_text(
        json.dumps(sanitize_json(report), indent=2), encoding="utf-8"
    )
    log(f"best_golden_f1={best_golden:.3f} @ ep{best_epoch} ckpt={final_ckpt}")


if __name__ == "__main__":
    main()
