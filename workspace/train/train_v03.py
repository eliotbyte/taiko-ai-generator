#!/usr/bin/env python3
"""v0.3 song context: past-chunk ref + GRU TBPTT, overlap stitch at inference."""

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
    CONTEXT_SEQ_LEN,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_VRAM_GB,
    DEFAULT_NUM_WORKERS,
    N_V01_CLASSES,
    RECURRENT_HIDDEN,
    V01_STAGE,
)
from train.context_dataset import SongContextSequenceDataset  # noqa: E402
from train.eval_golden import eval_golden_inference  # noqa: E402
from train.loader_util import log_loader_plan  # noqa: E402
from train.model import SongContextGridModel  # noqa: E402
from train.songs import load_golden_ids, load_holdout_ids, select_m3_songs  # noqa: E402

OUT_DIR = _ROOT / "workspace" / "train" / "outputs" / "v03"
V01_CKPT = _ROOT / "workspace" / "train" / "outputs" / "v01" / "v01_grid.pt"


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


def collate_sequences(batch: list[dict]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key in SongContextSequenceDataset.TENSOR_KEYS:
        out[key] = torch.stack([b[key] for b in batch])
    return out


def load_init(model: SongContextGridModel, path: Path) -> None:
    if not path.is_file():
        log(f"no init at {path}")
        return
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    skip = {
        "note_head.weight",
        "note_head.bias",
        "slot_mlp.0.weight",
        "slot_mlp.0.bias",
        "slot_mlp.2.weight",
        "slot_mlp.2.bias",
        "past_type_embed.weight",
        "past_mask_proj.weight",
        "past_mask_proj.bias",
        "trunk_to_rec.weight",
        "trunk_to_rec.bias",
        "gru.weight_ih",
        "gru.weight_hh",
        "gru.bias_ih",
        "gru.bias_hh",
        "recurrent_proj.weight",
        "recurrent_proj.bias",
    }
    own = model.state_dict()
    compatible = {
        k: v
        for k, v in state.items()
        if k in own and k not in skip and own[k].shape == v.shape
    }
    model.load_state_dict(compatible, strict=False)
    log(f"init from {path} ({len(compatible)} tensors)")


def train_epoch(
    model: SongContextGridModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    scaler: GradScaler | None,
    note_weights: torch.Tensor,
    device: torch.device,
    *,
    max_vram_gb: float,
    past_ss_prob: float,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "l_note": 0.0}
    n = 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with autocast():
                loss, st = model.forward_sequence(
                    batch,
                    note_weights=note_weights,
                    past_ss_prob=past_ss_prob,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss, st = model.forward_sequence(
                batch,
                note_weights=note_weights,
                past_ss_prob=past_ss_prob,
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
    ap = argparse.ArgumentParser(description="v0.3 song context GRU + past chunk")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=CONTEXT_SEQ_LEN)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-vram-gb", type=float, default=DEFAULT_MAX_VRAM_GB)
    ap.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--past-ss-start", type=int, default=6)
    ap.add_argument("--past-ss-prob", type=float, default=0.3)
    ap.add_argument("--init", type=Path, default=V01_CKPT)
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
        f"v0.3 song context seq={args.seq_len} recurrent={RECURRENT_HIDDEN} "
        f"holdout={len(load_holdout_ids())} golden={len(golden_ids)}"
    )

    train_ids = select_m3_songs(split="train")
    val_ids = select_m3_songs(split="val")

    t0 = time.time()
    log("building train sequences…")
    train_ds = SongContextSequenceDataset(
        train_ids, seq_len=args.seq_len, storage=args.storage
    )
    log("building val sequences…")
    val_ds = SongContextSequenceDataset(
        val_ids, seq_len=args.seq_len, storage=args.storage
    )
    log(
        f"sequences train={len(train_ds)} val={len(val_ds)} "
        f"build={time.time() - t0:.0f}s"
    )
    log(log_loader_plan(batch_size=args.batch_size, num_workers=args.num_workers, storage=args.storage))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_sequences,
        persistent_workers=args.num_workers > 0,
    )

    model = SongContextGridModel(
        n_note_classes=N_V01_CLASSES,
        use_cascade=False,
        use_past_chunk=True,
        use_recurrent=True,
        recurrent_dim=RECURRENT_HIDDEN,
    ).to(device)
    load_init(model, args.init)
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
        ss = args.past_ss_prob if epoch >= args.past_ss_start else 0.0
        tr = train_epoch(
            model,
            train_loader,
            opt,
            scaler,
            note_weights,
            device,
            max_vram_gb=args.max_vram_gb,
            past_ss_prob=ss,
        )
        sched.step()

        golden_f1 = 0.0
        comp_bad = 0
        do_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs

        if do_eval:
            log(f"golden inference (context) ep {epoch}…")
            from inference.pipeline_context import ContextChartInference  # noqa: E402

            infer = ContextChartInference.from_model(model, device=str(device))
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
            "past_ss_prob": ss,
            "peak_vram_gb": vram_gb(),
        }
        history.append(row)

        if do_eval:
            log(
                f"ep {epoch:3d} loss={tr['loss']:.4f} golden_f1={golden_f1:.3f} "
                f"comp_bad={comp_bad}/10 ss={ss:.2f} vram={row['peak_vram_gb']:.2f}GB"
            )
        elif epoch % 5 == 0:
            log(f"ep {epoch:3d} loss={tr['loss']:.4f}")

    if best_state:
        model.load_state_dict(best_state)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / "v03_context.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "n_note_classes": N_V01_CLASSES,
            "use_cascade": False,
            "use_past_chunk": True,
            "use_recurrent": True,
            "recurrent_dim": RECURRENT_HIDDEN,
            "model_type": "SongContextGridModel",
            "best_golden_f1": best_golden,
            "epochs": len(history),
        },
        ckpt,
    )
    report = {
        "experiment": "v0.3_song_context",
        "seq_len": args.seq_len,
        "recurrent_hidden": RECURRENT_HIDDEN,
        "best_golden_f1": best_golden,
        "golden_ids": golden_ids,
        "history": history,
    }
    (args.out_dir / "v03_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    log(f"best_golden_f1={best_golden:.3f} ckpt={ckpt}")


if __name__ == "__main__":
    main()
