#!/usr/bin/env python3
"""Inter-onset interval + local density regularity (what 'breathing' looks like)."""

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

from train.constants import NOTE_TO_IDX, OVERLAP_SLOTS, STAGE_TO_IDX  # noqa: E402
from train.grid import stitch_overlap_predictions  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import load_model_from_checkpoint  # noqa: E402
from train.v10.roll_grammar import decode_slot_predictions, repair_roll_spans  # noqa: E402

REST = NOTE_TO_IDX["REST"]


def onset_times(labels: np.ndarray, times: np.ndarray) -> np.ndarray:
    return times[np.asarray(labels) != REST]


def ioi_stats(onsets: np.ndarray) -> dict[str, float]:
    if len(onsets) < 3:
        return {}
    ioi = np.diff(onsets)
    ioi = ioi[ioi > 1e-4]
    if len(ioi) < 2:
        return {}
    # regularity: CV of IOIs in mid range (ignore huge section gaps >2s)
    mid = ioi[ioi < 2.0]
    return {
        "n": float(len(ioi)),
        "median": float(np.median(ioi)),
        "mean": float(np.mean(ioi)),
        "cv": float(np.std(ioi) / max(np.mean(ioi), 1e-6)),
        "cv_mid": float(np.std(mid) / max(np.mean(mid), 1e-6)) if len(mid) > 2 else 0.0,
        "pct_0_25_0_5": float(100 * np.mean((ioi >= 0.25) & (ioi < 0.5))),
        "pct_0_5_1": float(100 * np.mean((ioi >= 0.5) & (ioi < 1.0))),
        "pct_1_2": float(100 * np.mean((ioi >= 1.0) & (ioi < 2.0))),
        "pct_ge2": float(100 * np.mean(ioi >= 2.0)),
    }


def local_density(labels: np.ndarray, times: np.ndarray, win: float = 2.0) -> np.ndarray:
    """Hit rate in sliding ~win-second windows (hop win/2)."""
    t = np.asarray(times)
    lab = np.asarray(labels)
    if len(t) == 0:
        return np.array([])
    t0, t1 = float(t[0]), float(t[-1])
    dens = []
    x = t0
    while x < t1:
        m = (t >= x) & (t < x + win)
        if m.any():
            dens.append(float((lab[m] != REST).mean()))
        x += win / 2
    return np.asarray(dens, dtype=np.float64)


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        _ROOT / "workspace/train/outputs/v10/t15-v04-stabilize/best.pt"
    )
    difficulty = sys.argv[2] if len(sys.argv) > 2 else "Normal"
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
    thr = float(getattr(cfg, "presence_threshold", 0.35))

    by_song: dict[str, list[int]] = {}
    for i in range(len(ds)):
        if ds.stage_at(i) != stage_idx:
            continue
        by_song.setdefault(ds.song_id_at(i), []).append(i)

    print(f"ckpt={ckpt.name} stage={difficulty}")

    rows = {"gt": [], "pred": []}
    dens_cv = {"gt": [], "pred": []}

    for sid, indices in sorted(by_song.items()):
        indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
        tensors = [ds[idx] for idx in indices]
        keys = list(tensors[0].keys())
        stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
        loader = DataLoader(
            TensorDataset(*stacked.values()), batch_size=64, shuffle=False
        )
        cp: list[list[int]] = []
        cg: list[list[int]] = []
        ct: list[list[float]] = []
        offset = 0
        with torch.no_grad():
            for batch_tuple in loader:
                batch = {k: batch_tuple[i].to(device) for i, k in enumerate(keys)}
                out = model(batch)
                full = decode_slot_predictions(
                    out["note_logits"],
                    out.get("presence_logits"),
                    class_set=cfg.class_set,
                    presence_threshold=thr,
                    repair=True,
                )
                bs = full.shape[0]
                for j in range(bs):
                    idx = indices[offset + j]
                    cp.append(full[j].tolist())
                    cg.append(ds.full_note_labels_at(idx).tolist())
                    ct.append(ds.chart_times_at(idx).tolist())
                offset += bs

        pred = np.asarray(
            repair_roll_spans(
                stitch_overlap_predictions(cp, overlap_slots=OVERLAP_SLOTS)
            ),
            dtype=np.int64,
        )
        gt = np.asarray(
            stitch_overlap_predictions(cg, overlap_slots=OVERLAP_SLOTS), dtype=np.int64
        )
        times = np.asarray(
            stitch_overlap_predictions(ct, overlap_slots=OVERLAP_SLOTS),
            dtype=np.float64,
        )
        for name, seq in (("gt", gt), ("pred", pred)):
            st = ioi_stats(onset_times(seq, times))
            if st:
                rows[name].append(st)
            d = local_density(seq, times, win=2.0)
            if len(d) > 2:
                dens_cv[name].append(float(np.std(d) / max(np.mean(d), 1e-6)))

    for name in ("gt", "pred"):
        rs = rows[name]
        print(f"\n=== {name} IOI ===")
        if not rs:
            print("  empty")
            continue
        keys = [
            "median",
            "mean",
            "cv",
            "cv_mid",
            "pct_0_25_0_5",
            "pct_0_5_1",
            "pct_1_2",
            "pct_ge2",
        ]
        for k in keys:
            vals = [r[k] for r in rs]
            print(f"  {k}: {np.mean(vals):.3f}")
        print(
            f"  local_density_cv(2s win): {np.mean(dens_cv[name]):.3f} "
            f"(higher=more phrase/gap contrast)"
        )


if __name__ == "__main__":
    main()
