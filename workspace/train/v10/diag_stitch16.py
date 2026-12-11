#!/usr/bin/env python3
"""Detect 16-slot periodic holes (chunk-stitch artifact)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
_v10 = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if Path(p).resolve() != Path(_v10).resolve()]
sys.path.insert(0, str(_WS))

from train.constants import (  # noqa: E402
    NOTE_TO_IDX,
    OVERLAP_SLOTS,
    SLOTS_PER_CHUNK,
    STAGE_TO_IDX,
)
from train.grid import stitch_overlap_predictions  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import load_model_from_checkpoint  # noqa: E402
from train.v10.roll_grammar import decode_slot_predictions, stitch_decode_with_gap_fill  # noqa: E402

REST = NOTE_TO_IDX["REST"]


def period_profile(labels: np.ndarray, period: int = 32) -> np.ndarray:
    hit = np.zeros(period, dtype=np.float64)
    cnt = np.zeros(period, dtype=np.float64)
    for i, lab in enumerate(labels):
        hit[i % period] += float(lab != REST)
        cnt[i % period] += 1.0
    return hit / np.maximum(cnt, 1.0)


def exact16_rest_runs(labels: np.ndarray) -> tuple[int, int, float]:
    n16 = 0
    n_runs = 0
    long_slots = 0
    i = 0
    n = len(labels)
    while i < n:
        if int(labels[i]) != REST:
            i += 1
            continue
        j = i + 1
        while j < n and int(labels[j]) == REST:
            j += 1
        n_runs += 1
        leng = j - i
        if leng == 16:
            n16 += 1
        if leng >= 12:
            long_slots += leng
        i = j
    return n16, n_runs, long_slots / max(n, 1)


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        _ROOT / "workspace/train/outputs/v10/t15-v04-stabilize/best.pt"
    )
    difficulty = sys.argv[2] if len(sys.argv) > 2 else "Oni"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(ckpt, device)
    model.eval()
    ids = [
        e["id"]
        for e in json.loads(
            (_ROOT / "workspace/train/outputs/v09/golden_strip/manifest.json").read_text(
                encoding="utf-8"
            )
        )
    ]
    ds = V10ChartDataset(
        ids, **{**v10_dataset_kwargs(cfg, "mmap"), "stages": tuple(cfg.stages)}
    )
    stage_idx = STAGE_TO_IDX[difficulty]

    by_song: dict[str, list[int]] = {}
    for i in range(len(ds)):
        if ds.stage_at(i) != stage_idx:
            continue
        by_song.setdefault(ds.song_id_at(i), []).append(i)

    half_a: list[float] = []
    half_b: list[float] = []
    prof_pred = np.zeros(SLOTS_PER_CHUNK)
    prof_gt = np.zeros(SLOTS_PER_CHUNK)
    prof_n = 0
    tot_p16 = tot_pr = tot_g16 = tot_gr = 0
    odd_even_pred = [0.0, 0.0]
    odd_even_gt = [0.0, 0.0]
    odd_even_n = [0.0, 0.0]

    for sid, indices in sorted(by_song.items()):
        indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
        tensors = [ds[idx] for idx in indices]
        keys = list(tensors[0].keys())
        stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
        loader = DataLoader(
            TensorDataset(*stacked.values()), batch_size=64, shuffle=False
        )
        cg: list[list[int]] = []
        cu: list[list[int]] = []
        ct: list[list[float]] = []
        cgt: list[list[int]] = []
        offset = 0
        with torch.no_grad():
            for bt in loader:
                batch = {k: bt[i].to(device) for i, k in enumerate(keys)}
                out = model(batch)
                gated, ungated = decode_slot_predictions(
                    out["note_logits"],
                    out.get("presence_logits"),
                    class_set=cfg.class_set,
                    presence_threshold=0.35,
                    repair=False,
                    fill_gaps=False,
                    return_ungated=True,
                )
                bs = gated.shape[0]
                for j in range(bs):
                    idx = indices[offset + j]
                    g = gated[j]
                    half_a.append(float((g[:OVERLAP_SLOTS] != REST).mean()))
                    half_b.append(float((g[OVERLAP_SLOTS:] != REST).mean()))
                    cg.append(g.tolist())
                    cu.append(ungated[j].tolist())
                    ct.append(ds.chart_times_at(idx).tolist())
                    cgt.append(ds.full_note_labels_at(idx).tolist())
                offset += bs

        _, pred = stitch_decode_with_gap_fill(
            cg, cu, ct, overlap_slots=OVERLAP_SLOTS, gap_s=0.75, repair=True
        )
        pred_a = np.asarray(pred, dtype=np.int64)
        gt_a = np.asarray(
            stitch_overlap_predictions(cgt, overlap_slots=OVERLAP_SLOTS), dtype=np.int64
        )
        prof_pred += period_profile(pred_a)
        prof_gt += period_profile(gt_a)
        prof_n += 1
        p16, pr, _ = exact16_rest_runs(pred_a)
        g16, gr, _ = exact16_rest_runs(gt_a)
        tot_p16 += p16
        tot_pr += pr
        tot_g16 += g16
        tot_gr += gr
        for i, lab in enumerate(pred_a):
            band = (i // OVERLAP_SLOTS) % 2
            odd_even_pred[band] += float(lab != REST)
            odd_even_n[band] += 1.0
        for i, lab in enumerate(gt_a):
            band = (i // OVERLAP_SLOTS) % 2
            odd_even_gt[band] += float(lab != REST)

        print(
            f"{sid[-40:]}: pred_hit={(pred_a!=REST).mean():.3f} "
            f"exact16_REST={p16}/{pr} | gt exact16={g16}/{gr}"
        )

    print(f"\n=== {difficulty} aggregate ckpt={ckpt.name} ===")
    print(
        f"chunk-local half hit: first16={np.mean(half_a):.3f} "
        f"last16={np.mean(half_b):.3f} delta={np.mean(half_a)-np.mean(half_b):+.3f}"
    )
    print(
        f"stitched bands (16-slot): even_hit={odd_even_pred[0]/odd_even_n[0]:.3f} "
        f"odd_hit={odd_even_pred[1]/odd_even_n[1]:.3f} | "
        f"gt even={odd_even_gt[0]/odd_even_n[0]:.3f} odd={odd_even_gt[1]/odd_even_n[1]:.3f}"
    )
    print(f"exact-16 REST runs: pred {tot_p16}/{tot_pr} gt {tot_g16}/{tot_gr}")
    pp = prof_pred / max(prof_n, 1)
    pg = prof_gt / max(prof_n, 1)
    print("pred hit@slot%32:", " ".join(f"{x:.2f}" for x in pp))
    print("gt   hit@slot%32:", " ".join(f"{x:.2f}" for x in pg))
    print(
        f"pred first16_mean={pp[:16].mean():.3f} last16_mean={pp[16:].mean():.3f} "
        f"| gt {pg[:16].mean():.3f} / {pg[16:].mean():.3f}"
    )


if __name__ == "__main__":
    main()
