#!/usr/bin/env python3
"""M1: overfit CascadeGridModel on one song (Easy)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[2]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.constants import DEFAULT_SONG_ID, NOTE_CLASSES, SCROLL_BUCKETS, SLOTS_PER_CHUNK
from train.dataset import M1SongDataset
from train.model import CascadeGridModel

OUT_DIR = _ROOT / "workspace" / "train" / "outputs"


def slot_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    return float((pred == labels).float().mean().item())


def train_epoch(
    model: CascadeGridModel,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    note_weights: torch.Tensor,
    device: torch.device,
    *,
    lambda_gogo: float = 0.5,
    lambda_scroll: float = 0.3,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "note_acc": 0.0, "gogo_acc": 0.0, "scroll_acc": 0.0}
    n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch)
        note_logits = out["note_logits"].reshape(-1, out["note_logits"].shape[-1])
        gogo_logits = out["gogo_logits"].reshape(-1, 2)
        scroll_logits = out["scroll_logits"].reshape(-1, out["scroll_logits"].shape[-1])

        note_y = batch["note_labels"].reshape(-1)
        gogo_y = batch["gogo_labels"].reshape(-1)
        scroll_y = batch["scroll_labels"].reshape(-1)

        l_note = F.cross_entropy(note_logits, note_y, weight=note_weights)
        l_gogo = F.cross_entropy(gogo_logits, gogo_y)
        l_scroll = F.cross_entropy(scroll_logits, scroll_y)
        loss = l_note + lambda_gogo * l_gogo + lambda_scroll * l_scroll

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        totals["loss"] += float(loss.item())
        totals["note_acc"] += slot_accuracy(out["note_logits"], batch["note_labels"])
        totals["gogo_acc"] += slot_accuracy(out["gogo_logits"], batch["gogo_labels"])
        totals["scroll_acc"] += slot_accuracy(out["scroll_logits"], batch["scroll_labels"])
        n += 1

    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def eval_full_song(
    model: CascadeGridModel,
    dataset: M1SongDataset,
    device: torch.device,
) -> dict:
    model.eval()
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    batch = next(iter(loader))
    batch = {k: v.to(device) for k, v in batch.items()}
    out = model(batch)

    note_pred = out["note_logits"].argmax(dim=-1).cpu().numpy()
    note_gt = batch["note_labels"].cpu().numpy()
    gogo_pred = out["gogo_logits"].argmax(dim=-1).cpu().numpy()
    scroll_pred = out["scroll_logits"].argmax(dim=-1).cpu().numpy()

    correct = note_pred == note_gt
    slot_acc = float(correct.mean())

    rows = []
    slot_i = 0
    for ch_idx, sample in enumerate(dataset.samples):
        for si in range(SLOTS_PER_CHUNK):
            rows.append(
                {
                    "slot": slot_i,
                    "chunk": ch_idx,
                    "beat_in_chunk": si,
                    "gt_note": NOTE_CLASSES[int(note_gt[ch_idx, si])],
                    "pred_note": NOTE_CLASSES[int(note_pred[ch_idx, si])],
                    "ok": bool(correct[ch_idx, si]),
                    "gt_gogo": int(sample.gogo_labels[si]),
                    "pred_gogo": int(gogo_pred[ch_idx, si]),
                    "gt_scroll": SCROLL_BUCKETS[int(sample.scroll_labels[si])],
                    "pred_scroll": SCROLL_BUCKETS[int(scroll_pred[ch_idx, si])],
                }
            )
            slot_i += 1

    return {"slot_acc": slot_acc, "rows": rows, "note_pred": note_pred, "note_gt": note_gt}


def plot_slots(result: dict, out_path: Path, song_id: str) -> None:
    gt = result["note_gt"].reshape(-1)
    pred = result["note_pred"].reshape(-1)
    n = len(gt)
    fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)

    axes[0].imshow(gt[np.newaxis, :], aspect="auto", cmap="tab20", vmin=0, vmax=12)
    axes[0].set_title(f"GT notes — {song_id}")
    axes[0].set_yticks([])

    axes[1].imshow(pred[np.newaxis, :], aspect="auto", cmap="tab20", vmin=0, vmax=12)
    axes[1].set_title(f"Pred notes (slot acc {result['slot_acc']:.1%})")
    axes[1].set_xlabel("slot index")
    axes[1].set_yticks([])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="M1 overfit one song")
    ap.add_argument("--song-id", default=DEFAULT_SONG_ID)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = full batch")
    ap.add_argument("--target-acc", type=float, default=0.95)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ds = M1SongDataset(args.song_id)
    print(f"song={args.song_id!r} chunks={len(ds)} labels: {ds.label_summary()}")

    batch_size = len(ds) if args.batch_size <= 0 else min(args.batch_size, len(ds))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    model = CascadeGridModel().to(device)
    note_weights = ds.note_class_weights.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_acc = 0.0
    best_state: dict | None = None
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        stats = train_epoch(model, loader, opt, note_weights, device)
        sched.step()
        result = eval_full_song(model, ds, device)
        stats["slot_acc"] = result["slot_acc"]
        history.append(stats)
        if result["slot_acc"] > best_acc:
            best_acc = result["slot_acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 20 == 0 or result["slot_acc"] >= args.target_acc:
            print(
                f"epoch {epoch:4d} loss={stats['loss']:.4f} "
                f"note_acc={stats['note_acc']:.3f} slot_acc={result['slot_acc']:.3f}"
            )

        if result["slot_acc"] >= args.target_acc:
            print(f"target slot acc {args.target_acc:.0%} reached at epoch {epoch}")
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_acc = result["slot_acc"]
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    result = eval_full_song(model, ds, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.out_dir / "m1_overfit.pt"
    torch.save(
        {
            "song_id": args.song_id,
            "model": model.state_dict(),
            "slot_acc": best_acc,
            "epochs": len(history),
        },
        ckpt,
    )

    plot_path = args.out_dir / "slots_gt_vs_pred.png"
    plot_slots(result, plot_path, args.song_id)

    report = {
        "song_id": args.song_id,
        "n_chunks": len(ds),
        "n_slots": len(ds.all_slots),
        "best_slot_acc": best_acc,
        "final_slot_acc": result["slot_acc"],
        "epochs": len(history),
        "device": str(device),
        "wrong_slots": [r for r in result["rows"] if not r["ok"]],
    }
    report_path = args.out_dir / "m1_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"best_slot_acc={best_acc:.3f} checkpoint={ckpt}")
    print(f"plot={plot_path} report={report_path}")


if __name__ == "__main__":
    main()
