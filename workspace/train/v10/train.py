#!/usr/bin/env python3
"""v10 slot classifier: M3 training + holdout exclusion + eval harness."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_VRAM_GB,
    DEFAULT_NUM_WORKERS,
    DEFAULT_STORAGE,
    STAGE_TO_IDX,
    STAGES,
    V01_STAGE,
)
from train.loader_util import log_loader_plan, make_train_loader  # noqa: E402
from train.songs import load_golden_ids, load_holdout_ids, select_m3_songs  # noqa: E402
from train.v10.config import ExperimentConfig  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import (  # noqa: E402
    eval_golden_v10,
    eval_per_stage,
    eval_type_macro_f1_val,
    eval_v10_dataset,
    format_metrics,
    load_model_from_checkpoint,
)
from train.v10.chart_metrics import format_chart_score  # noqa: E402
from train.v10.model import TaikoSlotModelV10  # noqa: E402
from train.v10.roll_grammar import (  # noqa: E402
    bigram_illegal_mass,
    illegal_transition_matrix,
)
from train.weights import compute_note_class_weights  # noqa: E402

DEFAULT_OUT = _ROOT / "workspace" / "train" / "outputs" / "v10"
LOG_EVERY_STEPS = 50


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_stages(all_stages: bool) -> tuple[str, ...]:
    return STAGES if all_stages else (V01_STAGE,)


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    stages = parse_stages(args.all_stages)
    out_dir = args.out_dir / args.run_name
    kw: dict = {
        "audio_tower": args.audio_tower,
        "time_bias": args.time_bias,
        "time_bias_lambda": args.time_bias_lambda,
        "n_decoder_layers": args.n_decoder_layers,
        "n_cross_layers": args.n_cross_layers,
        "class_set": args.class_set,
        "stages": stages,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "dropout": args.dropout,
        "n_mels": args.n_mels,
        "mel_frames": args.mel_frames,
        "rest_floor_ratio": args.rest_floor_ratio,
        "sustain_scale": args.sustain_scale,
        "out_dir": out_dir,
    }
    if args.batch_size is not None:
        kw["batch_size"] = args.batch_size
    if args.lr is not None:
        kw["lr"] = args.lr
    if args.weight_decay is not None:
        kw["weight_decay"] = args.weight_decay
    if args.epochs is not None:
        kw["epochs"] = args.epochs
    if args.amp is not None:
        kw["amp"] = args.amp
    return ExperimentConfig(**kw)


def dataset_kwargs(cfg: ExperimentConfig, storage: str) -> dict:
    return v10_dataset_kwargs(cfg, storage)


def note_weights_for_dataset(ds: V10ChartDataset, cfg: ExperimentConfig) -> torch.Tensor:
    w = ds.note_class_weights
    if cfg.class_set == "v04":
        from train.v04_labels import (
            N_V04_CLASSES,
            compute_v04_note_weights,
            remap_to_v04,
        )

        counts = np.zeros(N_V04_CLASSES, dtype=np.float64)
        if ds.base.storage == "mmap":
            seen: set[str] = set()
            for ref in ds.base.refs:
                key = str(ref.cache_path)
                if key in seen:
                    continue
                seen.add(key)
                with np.load(ref.cache_path, mmap_mode="r", allow_pickle=False) as z:
                    flat = remap_to_v04(z["note_labels"].reshape(-1))
                    for c in range(N_V04_CLASSES):
                        counts[c] += float((flat == c).sum())
        else:
            for s in ds.base.samples:
                for lbl in remap_to_v04(s.note_labels):
                    counts[int(lbl)] += 1.0
        return compute_v04_note_weights(
            counts,
            sustain_scale=cfg.sustain_scale,
            rest_floor_ratio=cfg.rest_floor_ratio,
            ka_boost=getattr(cfg, "ka_boost", 1.5),
            don_boost=getattr(cfg, "don_boost", 1.5),
        )
    if cfg.class_set == "full":
        counts = np.zeros(w.shape[0], dtype=np.float64)
        if ds.base.storage == "mmap":
            from train.chunk_cache import accumulate_label_counts

            seen: set[str] = set()
            for ref in ds.base.refs:
                key = str(ref.cache_path)
                if key in seen:
                    continue
                seen.add(key)
                accumulate_label_counts(ref.cache_path, counts)
        else:
            for s in ds.base.samples:
                for lbl in s.note_labels:
                    counts[int(lbl)] += 1.0
        w = compute_note_class_weights(
            counts,
            sustain_scale=cfg.sustain_scale,
            rest_floor_ratio=cfg.rest_floor_ratio,
        )
    return w


def compute_v10_loss(
    out: dict[str, torch.Tensor],
    labels: torch.Tensor,
    note_weights: torch.Tensor,
    cfg: ExperimentConfig,
    *,
    illegal_mat: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (total_loss, note_acc_tensor without .item())."""
    logits = out["note_logits"]
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_y = labels.reshape(-1)
    ce = F.cross_entropy(flat_logits, flat_y, weight=note_weights)
    loss = ce
    hit_w = float(getattr(cfg, "hit_ce_weight", 0.0) or 0.0)
    if hit_w > 0:
        hit_mask = flat_y > 0
        if hit_mask.any():
            hit_ce = F.cross_entropy(
                flat_logits[hit_mask],
                flat_y[hit_mask],
                weight=note_weights,
            )
            loss = loss + hit_w * hit_ce
    if cfg.presence_weight > 0 and "presence_logits" in out:
        gt_hit = (labels > 0).float()
        n_hit = gt_hit.sum().clamp(min=1.0)
        n_rest = (1.0 - gt_hit).sum().clamp(min=1.0)
        pos_w = (n_rest / n_hit).clamp(max=20.0)
        bce = F.binary_cross_entropy_with_logits(
            out["presence_logits"],
            gt_hit,
            pos_weight=pos_w,
        )
        loss = loss + cfg.presence_weight * bce
    if cfg.bigram_weight > 0 and cfg.class_set != "v01":
        mass = bigram_illegal_mass(
            logits, labels, class_set=cfg.class_set, illegal_mat=illegal_mat
        )
        loss = loss + cfg.bigram_weight * mass
    dens_w = float(getattr(cfg, "density_weight", 0.0) or 0.0)
    gap_w = float(getattr(cfg, "gap_weight", 0.0) or 0.0)
    if dens_w > 0 or gap_w > 0:
        if "presence_logits" in out:
            hit_p = out["presence_logits"].sigmoid()
        else:
            # fallback: 1 - P(REST)
            hit_p = 1.0 - F.softmax(logits, dim=-1)[..., 0]
        gt_hit = (labels > 0).float()
        pred_rate = hit_p.mean(dim=-1)
        gt_rate = gt_hit.mean(dim=-1)
        if dens_w > 0:
            under = F.relu(gt_rate - pred_rate)
            over = F.relu(pred_rate - gt_rate)
            loss = loss + dens_w * (2.0 * under + 0.5 * over).mean()
        if gap_w > 0:
            # soft long-rest: avg-pool rest mass (~16 slots ≈ 1–2s)
            rest_p = 1.0 - hit_p
            gt_rest = 1.0 - gt_hit
            # [B,1,S]
            rp = rest_p.unsqueeze(1)
            gr = gt_rest.unsqueeze(1)
            win = 16
            pad = win // 2
            rp_s = F.avg_pool1d(F.pad(rp, (pad, win - 1 - pad), mode="replicate"), win)
            gr_s = F.avg_pool1d(F.pad(gr, (pad, win - 1 - pad), mode="replicate"), win)
            # punish pred rest mass exceeding GT in each window
            loss = loss + gap_w * F.relu(rp_s - gr_s - 0.12).mean()
    acc = (flat_logits.argmax(-1) == flat_y).float().mean()
    return loss, acc


def train_epoch(
    model: TaikoSlotModelV10,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: GradScaler | None,
    note_weights: torch.Tensor,
    device: torch.device,
    cfg: ExperimentConfig,
    *,
    max_vram_gb: float,
    grad_clip: float = 1.0,
    illegal_mat: torch.Tensor | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = torch.zeros((), device=device)
    total_acc = torch.zeros((), device=device)
    n_steps = 0
    n_samples = 0
    t0 = time.time()
    for step, batch in enumerate(loader, start=1):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        bs = int(batch["note_labels"].shape[0])
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with autocast():
                out = model(batch)
                loss, acc = compute_v10_loss(
                    out, batch["note_labels"], note_weights, cfg, illegal_mat=illegal_mat
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            out = model(batch)
            loss, acc = compute_v10_loss(
                out, batch["note_labels"], note_weights, cfg, illegal_mat=illegal_mat
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        total_loss = total_loss + loss.detach()
        total_acc = total_acc + acc.detach()
        n_steps += 1
        n_samples += bs
        if step % LOG_EVERY_STEPS == 0:
            elapsed = max(time.time() - t0, 1e-6)
            log(
                f"  step {step} samples/sec={n_samples / elapsed:.0f} "
                f"vram={vram_gb():.2f}GB"
            )
        if device.type == "cuda" and vram_gb() > max_vram_gb:
            raise RuntimeError(
                f"VRAM {vram_gb():.2f}GB > cap {max_vram_gb:.1f}GB -- lower --batch-size"
            )
    elapsed = max(time.time() - t0, 1e-6)
    return {
        "loss": float(total_loss.item()) / max(n_steps, 1),
        "acc": float(total_acc.item()) / max(n_steps, 1),
        "samples_per_sec": n_samples / elapsed,
        "n_samples": float(n_samples),
        "elapsed_sec": elapsed,
    }


def save_checkpoint(
    path: Path,
    model: TaikoSlotModelV10,
    cfg: ExperimentConfig,
    *,
    epoch: int,
    best_chart_score: float,
    best_golden_f1: float = 0.0,
    best_val_macro_f1: float = 0.0,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "model": model.state_dict(),
        "config": cfg,
        "epoch": epoch,
        "best_chart_score": best_chart_score,
        "best_golden_f1": best_golden_f1,
        "best_val_macro_f1": best_val_macro_f1,
        "model_type": "TaikoSlotModelV10",
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def run_eval_only(args: argparse.Namespace, device: torch.device) -> None:
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_path = args.out_dir / args.run_name / "best.pt"
    model, cfg = load_model_from_checkpoint(ckpt_path, device)
    log(f"eval-only ckpt={ckpt_path} class_set={cfg.class_set} stages={cfg.stages}")

    val_ids = select_m3_songs(
        split="val", require_context=not args.no_context_filter
    )
    if args.limit_songs:
        val_ids = val_ids[: args.limit_songs]
    val_ds = V10ChartDataset(val_ids, **dataset_kwargs(cfg, args.storage))
    val_metrics = eval_v10_dataset(
        model,
        val_ds,
        device,
        class_set=cfg.class_set,
        batch_size=args.batch_size,
        stage=STAGE_TO_IDX[V01_STAGE] if V01_STAGE in cfg.stages else None,
        max_batches=args.eval_max_batches,
    )
    log(f"val {format_metrics(val_metrics)}")

    if len(cfg.stages) > 1:
        per_stage = eval_per_stage(
            model,
            val_ds,
            device,
            class_set=cfg.class_set,
            stages=cfg.stages,
            batch_size=args.batch_size,
        )
        for stage_name, m in per_stage.items():
            log(f"  {stage_name}: {format_metrics(m)}")

    if not args.skip_golden:
        g = eval_golden_v10(
            model,
            device,
            cfg,
            storage=args.storage,
            batch_size=min(args.batch_size, 128),
            limit=args.golden_limit,
        )
        log(
            f"golden_f1={g['golden_f1']:.3f} n_songs={g['n_songs']} "
            f"prec={g['precision']:.3f} rec={g['recall']:.3f}"
        )


def main() -> None:
    configure_stdio()
    ap = argparse.ArgumentParser(description="v10 slot classifier training")
    ap.add_argument("--run-name", default="default")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--max-vram-gb", type=float, default=DEFAULT_MAX_VRAM_GB)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument(
        "--storage",
        choices=("mmap", "ram"),
        default=DEFAULT_STORAGE,
        help="ram = keep all chunks in host RAM (fast); mmap = disk-backed (slow)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--golden-every", type=int, default=5)
    ap.add_argument("--golden-limit", type=int, default=None)
    ap.add_argument("--skip-golden", action="store_true")
    ap.add_argument("--target-golden-f1", type=float, default=0.35)
    ap.add_argument("--limit-songs", type=int, default=None)
    ap.add_argument("--eval-max-batches", type=int, default=None)
    ap.add_argument("--no-context-filter", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Warm-start weights from another v10 ckpt (same arch)",
    )
    # ExperimentConfig flags
    ap.add_argument("--audio-tower", choices=("mel", "mert"), default="mel")
    ap.add_argument("--time-bias", action="store_true")
    ap.add_argument("--time-bias-lambda", type=float, default=10.0)
    ap.add_argument("--n-decoder-layers", type=int, default=4)
    ap.add_argument("--n-cross-layers", type=int, default=1)
    ap.add_argument(
        "--class-set", "--classes", dest="class_set", choices=("v01", "v04", "full")
    )
    ap.add_argument("--all-stages", action="store_true")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--n-mels", type=int, default=80)
    ap.add_argument("--mel-frames", type=int, default=64)
    ap.add_argument("--rest-floor-ratio", type=float, default=2.0)
    ap.add_argument("--sustain-scale", type=float, default=0.25)
    ap.add_argument("--presence-weight", type=float, default=0.5)
    ap.add_argument("--bigram-weight", type=float, default=0.1)
    ap.add_argument("--presence-threshold", type=float, default=0.25)
    ap.add_argument("--ka-boost", type=float, default=1.5)
    ap.add_argument("--don-boost", type=float, default=1.5)
    ap.add_argument(
        "--hit-ce-weight",
        type=float,
        default=0.0,
        help="Extra CE on hit slots only (type focus)",
    )
    ap.add_argument(
        "--density-weight",
        type=float,
        default=1.5,
        help="Aux: under-density vs GT hit-rate (presence)",
    )
    ap.add_argument(
        "--gap-weight",
        type=float,
        default=1.25,
        help="Aux: soft long-rest windows exceeding GT",
    )
    ap.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="torch.compile (needs gcc in image; default off)",
    )
    ap.add_argument(
        "--roll-gate",
        type=float,
        default=0.8,
        help="v04: require golden roll_integrity >= this to save best.pt",
    )
    args = ap.parse_args()

    if args.class_set is None:
        args.class_set = "v01"

    cfg = build_config(args)
    cfg.presence_weight = args.presence_weight
    cfg.bigram_weight = args.bigram_weight
    cfg.presence_threshold = args.presence_threshold
    cfg.ka_boost = args.ka_boost
    cfg.don_boost = args.don_boost
    cfg.hit_ce_weight = args.hit_ce_weight
    cfg.density_weight = args.density_weight
    cfg.gap_weight = args.gap_weight
    if args.batch_size is None:
        cfg.batch_size = DEFAULT_BATCH_SIZE

    device = pick_device(args.device)
    if device.type == "cuda":
        setup_cuda(args.max_vram_gb)
        if not cfg.amp:
            log("AMP disabled")
    else:
        cfg.amp = False
        log("CUDA unavailable -- CPU fallback (very slow)")

    set_seed(args.seed)

    if args.eval_only:
        run_eval_only(args, device)
        return

    holdout = load_holdout_ids()
    golden_ids = sorted(load_golden_ids())
    log(f"holdout_excluded={len(holdout)} golden_eval={len(golden_ids)}")

    train_ids = select_m3_songs(
        split="train", require_context=not args.no_context_filter
    )
    val_ids = select_m3_songs(
        split="val", require_context=not args.no_context_filter
    )
    if args.limit_songs:
        train_ids = train_ids[: args.limit_songs]
        val_ids = val_ids[: max(1, min(args.limit_songs, len(val_ids)))]
    log(
        f"train_songs={len(train_ids)} val_songs={len(val_ids)} "
        f"stages={cfg.stages} class_set={cfg.class_set}"
    )

    if cfg.audio_tower == "mert":
        from train.dataset import load_unified_index
        from train.mert_cache import load_mert_tape

        unified = load_unified_index()
        need = list(dict.fromkeys(train_ids + val_ids))
        missing = [
            sid
            for sid in need
            if load_mert_tape(sid, unified[sid], _ROOT) is None
        ]
        if missing:
            raise SystemExit(
                f"MERT cache missing for {len(missing)} songs "
                f"(e.g. {missing[0]!r}). Warm train+val:\n"
                "  python workspace/warm_mert_cache.py --split train --limit N\n"
                "  python workspace/warm_mert_cache.py --split val --limit N"
            )

    t0 = time.time()
    log("building train dataset...")
    train_ds = V10ChartDataset(train_ids, **dataset_kwargs(cfg, args.storage))
    log("building val dataset...")
    val_ds = V10ChartDataset(val_ids, **dataset_kwargs(cfg, args.storage))
    # Rough host-RAM footprint for mel alone (float32 mel_frames×n_mels per chunk)
    mel_bytes = len(train_ds) * cfg.mel_frames * cfg.n_mels * 4
    log(
        f"chunks train={len(train_ds)} val={len(val_ds)} "
        f"build={time.time() - t0:.0f}s storage={args.storage} "
        f"train_mel≈{mel_bytes / (1024**3):.1f}GB"
    )

    note_weights = note_weights_for_dataset(train_ds, cfg).to(device)
    log(f"note_class_weights={note_weights.tolist()}")
    log(
        log_loader_plan(
            batch_size=cfg.batch_size,
            num_workers=args.num_workers,
            storage=args.storage,
        )
    )

    train_loader = make_train_loader(
        train_ds,
        batch_size=cfg.batch_size,
        device=device,
        num_workers=args.num_workers,
    )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.out_dir / "config.json")

    model = TaikoSlotModelV10(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"params={n_params / 1e6:.2f}M batch={cfg.batch_size} seed={args.seed}")

    if args.init_from is not None:
        init_path = args.init_from
        if not init_path.is_file():
            raise SystemExit(f"--init-from not found: {init_path}")
        blob = torch.load(init_path, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(blob["model"], strict=False)
        log(
            f"init-from={init_path} missing={len(missing)} unexpected={len(unexpected)}"
        )

    if args.compile and device.type == "cuda":
        try:
            model = torch.compile(model)  # type: ignore[assignment]
            log("torch.compile enabled")
        except Exception as exc:  # noqa: BLE001
            log(f"torch.compile skipped: {exc}")

    illegal_mat = None
    if cfg.class_set != "v01" and cfg.bigram_weight > 0:
        from train.v10.model import _n_classes

        illegal_mat = illegal_transition_matrix(
            cfg.class_set, _n_classes(cfg.class_set)
        ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    sched = None
    if args.lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = GradScaler() if cfg.amp and device.type == "cuda" else None

    best_chart_score = 0.0
    best_golden_f1 = 0.0
    best_val_macro_f1 = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    # Fallback when roll-gate blocks every candidate
    best_ungated_score = 0.0
    best_ungated_state: dict[str, torch.Tensor] | None = None
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tr = train_epoch(
            model,
            train_loader,
            opt,
            scaler,
            note_weights,
            device,
            cfg,
            max_vram_gb=args.max_vram_gb,
            illegal_mat=illegal_mat,
        )
        if sched is not None:
            sched.step()

        val_metrics: dict = {}
        golden_f1 = 0.0
        chart = 0.0
        chart_row: dict = {}
        do_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == cfg.epochs
        do_golden = (
            not args.skip_golden
            and golden_ids
            and (
                epoch == 1
                or epoch % args.golden_every == 0
                or epoch == cfg.epochs
            )
        )

        if do_eval:
            val_metrics = eval_v10_dataset(
                model,
                val_ds,
                device,
                class_set=cfg.class_set,
                batch_size=min(cfg.batch_size, 256),
                stage=STAGE_TO_IDX[V01_STAGE] if V01_STAGE in cfg.stages else None,
                max_batches=args.eval_max_batches,
            )

        if do_golden:
            # Mid-run: Normal-only (fast). Final epoch: all cfg.stages.
            golden_diff = (
                None
                if epoch == cfg.epochs and len(cfg.stages) > 1
                else (V01_STAGE if V01_STAGE in cfg.stages else cfg.stages[0])
            )
            log(
                f"chart eval ep {epoch} "
                f"stages={list(cfg.stages) if golden_diff is None else [golden_diff]}..."
            )
            g = eval_golden_v10(
                model,
                device,
                cfg,
                golden_ids=golden_ids,
                difficulty=golden_diff,
                storage=args.storage,
                batch_size=min(cfg.batch_size, 128),
                limit=args.golden_limit,
            )
            chart = float(g.get("chart_score", 0.0))
            golden_f1 = float(g.get("golden_f1", 0.0))
            roll_i = float(g.get("roll_integrity", 1.0))
            chart_row = {
                "chart_score": chart,
                "presence_f1": g.get("presence_f1"),
                "type_macro_f1": g.get("type_macro_f1"),
                "roll_integrity": roll_i,
                "onset_f1": g.get("onset_f1"),
                "composition_gate": g.get("composition_gate"),
                "per_stage": g.get("per_stage"),
            }
            raw_model = getattr(model, "_orig_mod", model)
            snap = {
                k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()
            }
            if chart > best_ungated_score:
                best_ungated_score = chart
                best_ungated_state = snap
            allow_best = True
            if cfg.class_set == "v04" and args.roll_gate > 0:
                pred_rolls = int(g.get("pred_roll_spans", 0) or 0)
                if pred_rolls > 0 and roll_i < args.roll_gate:
                    allow_best = False
                    log(
                        f"  roll gate block: integrity={roll_i:.3f} "
                        f"< {args.roll_gate:.2f} (pred_rolls={pred_rolls})"
                    )
            if allow_best and chart > best_chart_score:
                best_chart_score = chart
                best_golden_f1 = golden_f1
                best_state = snap
        elif do_eval and val_metrics:
            tmf1 = eval_type_macro_f1_val(
                model,
                val_ds,
                device,
                class_set=cfg.class_set,
                batch_size=min(cfg.batch_size, 256),
                stage=STAGE_TO_IDX[V01_STAGE] if V01_STAGE in cfg.stages else None,
                max_batches=args.eval_max_batches,
            )
            chart_row = {"type_macro_f1_val": tmf1}
            mf1 = float(val_metrics.get("macro_f1_no_rest", 0.0))
            if mf1 > best_val_macro_f1:
                best_val_macro_f1 = mf1
            if tmf1 > best_chart_score:
                best_chart_score = tmf1
                raw_model = getattr(model, "_orig_mod", model)
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in raw_model.state_dict().items()
                }

        row = {
            "epoch": epoch,
            **tr,
            "lr": float(opt.param_groups[0]["lr"]),
            "val": val_metrics,
            "golden_f1": golden_f1,
            "chart_score": chart,
            **{f"chart_{k}": v for k, v in chart_row.items() if k != "chart_score"},
            "peak_vram_gb": vram_gb(),
        }
        history.append(row)

        if do_eval or do_golden:
            val_str = format_metrics(val_metrics) if val_metrics else "val=skip"
            chart_str = (
                format_chart_score(
                    {
                        "chart_score": chart,
                        **{k: chart_row.get(k, 0) for k in (
                            "presence_f1",
                            "type_macro_f1",
                            "roll_integrity",
                            "onset_f1",
                            "composition_gate",
                        )},
                    }
                )
                if do_golden
                else f"type_macro_val={chart_row.get('type_macro_f1_val', 0):.3f}"
            )
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} acc={tr['acc']:.3f} "
                f"sps={tr.get('samples_per_sec', 0):.0f} "
                f"{val_str} {chart_str} golden_f1={golden_f1:.3f} "
                f"vram={row['peak_vram_gb']:.2f}GB"
            )
        else:
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} acc={tr['acc']:.3f} "
                f"sps={tr.get('samples_per_sec', 0):.0f} "
                f"vram={row['peak_vram_gb']:.2f}GB"
            )

        if do_golden and chart >= args.target_golden_f1:
            log(f"target chart_score {args.target_golden_f1:.2f} reached ep {epoch}")
            break

    save_model = getattr(model, "_orig_mod", model)
    # Preserve final-epoch weights before swapping in best.
    save_checkpoint(
        cfg.out_dir / "last.pt",
        save_model,
        cfg,
        epoch=len(history),
        best_chart_score=best_chart_score,
        best_golden_f1=best_golden_f1,
        best_val_macro_f1=best_val_macro_f1,
        extra={
            "train_songs": len(train_ids),
            "val_songs": len(val_ids),
            "seed": args.seed,
            "history": history,
            "ungated_chart_score": best_ungated_score,
        },
    )
    if best_ungated_state is not None and (
        best_state is None or best_ungated_score > best_chart_score + 1e-6
    ):
        log(
            f"using ungated best chart={best_ungated_score:.3f} "
            f"(gated={best_chart_score:.3f})"
        )
        best_state = best_ungated_state
        best_chart_score = best_ungated_score
    if best_state is not None:
        save_model.load_state_dict(best_state)
    save_checkpoint(
        cfg.out_dir / "best.pt",
        save_model,
        cfg,
        epoch=len(history),
        best_chart_score=best_chart_score,
        best_golden_f1=best_golden_f1,
        best_val_macro_f1=best_val_macro_f1,
    )

    cfg_dict = asdict(cfg)
    cfg_dict["stages"] = list(cfg.stages)
    cfg_dict["out_dir"] = str(cfg.out_dir)
    report = {
        "run_name": args.run_name,
        "config": cfg_dict,
        "best_chart_score": best_chart_score,
        "best_golden_f1": best_golden_f1,
        "best_val_macro_f1": best_val_macro_f1,
        "golden_ids": golden_ids,
        "train_songs": len(train_ids),
        "val_songs": len(val_ids),
        "note_class_weights": note_weights.detach().cpu().tolist(),
        "seed": args.seed,
        "device": str(device),
        "history": history,
    }
    (cfg.out_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    log(f"best_chart_score={best_chart_score:.3f} out={cfg.out_dir}")


if __name__ == "__main__":
    main()
