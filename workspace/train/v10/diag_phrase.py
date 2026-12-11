#!/usr/bin/env python3
"""Phrase-level density: merge micro-REST gaps, compare phrase/gap lengths."""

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


def phrase_stats(
    labels: np.ndarray, times: np.ndarray, merge_gap: float = 0.75
) -> tuple[list[float], list[float]]:
    lab = np.asarray(labels)
    t = np.asarray(times)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    runs: list[tuple[str, float]] = []
    i = 0
    n = len(lab)
    while i < n:
        j = i
        is_rest = int(lab[i]) == REST
        while j < n and (int(lab[j]) == REST) == is_rest:
            j += 1
        dur = float(t[j - 1] - t[i]) + dt
        runs.append(("R" if is_rest else "H", dur))
        i = j
    phrases: list[float] = []
    gaps: list[float] = []
    cur: float | None = None
    for kind, dur in runs:
        if kind == "H":
            cur = dur if cur is None else cur + dur
        else:
            if cur is None:
                continue
            if dur < merge_gap:
                cur += dur
            else:
                phrases.append(cur)
                gaps.append(dur)
                cur = None
    if cur is not None:
        phrases.append(cur)
    return phrases, gaps


def pct(xs: list[float], lo: float, hi: float) -> float:
    if not xs:
        return 0.0
    return 100.0 * sum(1 for x in xs if lo <= x < hi) / len(xs)


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        _ROOT / "workspace/train/outputs/v10/t15-v04-stabilize/best.pt"
    )
    difficulty = sys.argv[2] if len(sys.argv) > 2 else "Normal"
    merge = float(sys.argv[3]) if len(sys.argv) > 3 else 0.75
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

    print(f"ckpt={ckpt.name} stage={difficulty} merge_gap={merge}s thr={thr}")

    agg = {
        "gt": {"hit": [], "ph": [], "gap": []},
        "pred": {"hit": [], "ph": [], "gap": []},
    }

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

        pred = repair_roll_spans(
            stitch_overlap_predictions(cp, overlap_slots=OVERLAP_SLOTS)
        ).tolist()
        gt = stitch_overlap_predictions(cg, overlap_slots=OVERLAP_SLOTS)
        times = np.asarray(
            stitch_overlap_predictions(ct, overlap_slots=OVERLAP_SLOTS),
            dtype=np.float64,
        )
        for name, seq in (("gt", gt), ("pred", pred)):
            arr = np.asarray(seq, dtype=np.int64)
            agg[name]["hit"].append(float((arr != REST).mean()))
            ph, gap = phrase_stats(arr, times, merge_gap=merge)
            agg[name]["ph"].extend(ph)
            agg[name]["gap"].extend(gap)

    for name in ("gt", "pred"):
        ph = agg[name]["ph"]
        gap = agg[name]["gap"]
        print(f"\n=== {name} ===")
        print(
            f"hit_rate={np.mean(agg[name]['hit']):.3f} "
            f"phrases={len(ph)} gaps={len(gap)} "
            f"gaps/song={len(gap)/max(len(by_song),1):.1f}"
        )
        if ph:
            print(
                f"phrase median={np.median(ph):.2f}s mean={np.mean(ph):.2f}s | "
                f"<2={pct(ph,0,2):.0f}% 2-4={pct(ph,2,4):.0f}% "
                f"4-8={pct(ph,4,8):.0f}% >=8={pct(ph,8,1e9):.0f}%"
            )
        if gap:
            print(
                f"GAP    median={np.median(gap):.2f}s mean={np.mean(gap):.2f}s | "
                f"0.75-1.5={pct(gap,0.75,1.5):.0f}% 1.5-3={pct(gap,1.5,3):.0f}% "
                f"3-5={pct(gap,3,5):.0f}% >=5={pct(gap,5,1e9):.0f}%"
            )


if __name__ == "__main__":
    main()
