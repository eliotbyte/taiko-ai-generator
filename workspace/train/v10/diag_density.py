#!/usr/bin/env python3
"""Compare GT vs pred hit density + silence-run stats on golden."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
# Script lives in .../train/v10/ — that dir is on sys.path[0] and shadows
# package `train` via local train.py. Put workspace first and drop v10 cwd.
_v10 = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if Path(p).resolve() != Path(_v10).resolve()]
sys.path.insert(0, str(_WS))

from train.constants import NOTE_TO_IDX, OVERLAP_SLOTS, STAGE_TO_IDX  # noqa: E402
from train.grid import stitch_overlap_predictions  # noqa: E402
from train.v04_labels import V04_TO_FULL  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import load_model_from_checkpoint  # noqa: E402
from train.v10.roll_grammar import decode_slot_predictions, repair_roll_spans  # noqa: E402

REST = NOTE_TO_IDX["REST"]


def _run_durs(labels: np.ndarray, times: np.ndarray) -> tuple[list[float], list[float]]:
    hit_runs: list[float] = []
    rest_runs: list[float] = []
    i = 0
    n = len(labels)
    slot_dt = float(np.median(np.diff(times))) if n > 1 else 0.1
    while i < n:
        j = i
        is_rest = int(labels[i]) == REST
        while j < n and (int(labels[j]) == REST) == is_rest:
            j += 1
        dur = float(times[j - 1] - times[i]) + slot_dt
        (rest_runs if is_rest else hit_runs).append(dur)
        i = j
    return hit_runs, rest_runs


def _pct(xs: list[float], lo: float, hi: float) -> float:
    if not xs:
        return 0.0
    return 100.0 * sum(1 for x in xs if lo <= x < hi) / len(xs)


def _print_runs(tag: str, runs: list[float]) -> None:
    if not runs:
        print(f"  {tag}: empty")
        return
    print(
        f"  {tag}: n={len(runs)} median={np.median(runs):.2f}s "
        f"mean={np.mean(runs):.2f}s p90={np.percentile(runs, 90):.2f}s"
    )
    print(
        f"    hist <1={_pct(runs,0,1):.0f}% 1-2={_pct(runs,1,2):.0f}% "
        f"2-4={_pct(runs,2,4):.0f}% 4-8={_pct(runs,4,8):.0f}% "
        f">=8={_pct(runs,8,1e9):.0f}%"
    )


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        _ROOT / "workspace/train/outputs/v10/t15-v04-stabilize/best.pt"
    )
    difficulty = sys.argv[2] if len(sys.argv) > 2 else "Normal"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(ckpt, device)
    model.eval()
    man = json.loads(
        (_ROOT / "workspace/train/outputs/v09/golden_strip/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    ids = [e["id"] for e in man]
    stages = tuple(cfg.stages) if getattr(cfg, "stages", None) else (difficulty,)
    ds = V10ChartDataset(ids, **{**v10_dataset_kwargs(cfg, "mmap"), "stages": stages})
    stage_idx = STAGE_TO_IDX[difficulty]
    thr = float(getattr(cfg, "presence_threshold", 0.35))

    by_song: dict[str, list[int]] = {}
    for i in range(len(ds)):
        if ds.stage_at(i) != stage_idx:
            continue
        by_song.setdefault(ds.song_id_at(i), []).append(i)

    print(f"ckpt={ckpt.name} stage={difficulty} songs={len(by_song)} thr={thr}")
    print("chunk=8 beats (~2.7–4s @120–180bpm) overlap=4 beats")

    agg = {
        "gt": {"hit": [], "notes": [], "hr": [], "rr": []},
        "pred": {"hit": [], "notes": [], "hr": [], "rr": []},
        "raw": {"hit": [], "notes": [], "hr": [], "rr": []},
    }

    for sid, indices in sorted(by_song.items()):
        indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
        tensors = [ds[idx] for idx in indices]
        keys = list(tensors[0].keys())
        stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
        loader = DataLoader(
            TensorDataset(*stacked.values()),
            batch_size=64,
            shuffle=False,
        )
        chunk_preds: list[list[int]] = []
        chunk_raw: list[list[int]] = []
        chunk_gt: list[list[int]] = []
        chunk_times: list[list[float]] = []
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
                    repair=cfg.class_set != "v01",
                )
                raw_v = out["note_logits"].argmax(dim=-1).detach().cpu().numpy()
                if cfg.class_set == "v04":
                    raw_full = V04_TO_FULL[raw_v]
                else:
                    raw_full = raw_v
                bs = full.shape[0]
                for j in range(bs):
                    idx = indices[offset + j]
                    chunk_preds.append(full[j].tolist())
                    chunk_raw.append(raw_full[j].tolist())
                    chunk_gt.append(ds.full_note_labels_at(idx).tolist())
                    chunk_times.append(ds.chart_times_at(idx).tolist())
                offset += bs

        pred_idx = stitch_overlap_predictions(chunk_preds, overlap_slots=OVERLAP_SLOTS)
        if cfg.class_set != "v01":
            pred_idx = repair_roll_spans(pred_idx).tolist()
        raw_idx = stitch_overlap_predictions(chunk_raw, overlap_slots=OVERLAP_SLOTS)
        gt_idx = stitch_overlap_predictions(chunk_gt, overlap_slots=OVERLAP_SLOTS)
        times = np.asarray(
            stitch_overlap_predictions(chunk_times, overlap_slots=OVERLAP_SLOTS),
            dtype=np.float64,
        )

        for name, seq in (("gt", gt_idx), ("pred", pred_idx), ("raw", raw_idx)):
            arr = np.asarray(seq, dtype=np.int64)
            hit = float((arr != REST).mean())
            agg[name]["hit"].append(hit)
            agg[name]["notes"].append(int((arr != REST).sum()))
            hr, rr = _run_durs(arr, times)
            agg[name]["hr"].extend(x for x in hr if x >= 0.15)
            agg[name]["rr"].extend(x for x in rr if x >= 0.15)

    for name in ("gt", "pred", "raw"):
        a = agg[name]
        print(f"\n=== {name} ===")
        print(
            f"  hit_rate={np.mean(a['hit']):.3f}±{np.std(a['hit']):.3f} "
            f"notes/song={np.mean(a['notes']):.0f} "
            f"(pred/gt notes={(np.mean(a['notes'])/max(np.mean(agg['gt']['notes']),1)):.2f}x)"
        )
        _print_runs("HIT runs", a["hr"])
        _print_runs("REST runs", a["rr"])


if __name__ == "__main__":
    main()
