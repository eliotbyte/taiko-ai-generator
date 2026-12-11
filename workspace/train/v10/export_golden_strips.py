#!/usr/bin/env python3
"""Export v10 stitched preds as golden_strip sd_pred_*.png for the player dropdown.

Keeps mel + GT chart untouched. Fills all 4 course rows when ckpt was trained
with --all-stages; otherwise fills available stages (others REST).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[3]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from render_sd_chart_images import COURSES, IDX_RGB, save_png  # noqa: E402
from train.constants import OVERLAP_SLOTS, STAGE_TO_IDX  # noqa: E402
from train.v10.dataset import V10ChartDataset, v10_dataset_kwargs  # noqa: E402
from train.v10.eval import load_model_from_checkpoint  # noqa: E402
from train.v10.roll_grammar import (  # noqa: E402
    decode_slot_predictions,
    stitch_decode_with_gap_fill,
)

DEFAULT_GOLDEN = (
    _ROOT / "workspace/train/outputs/v09/golden_strip"
)


def render_chart_strip(
    note_idx_4: np.ndarray,
    *,
    cell_w: int,
    cell_h: int,
) -> np.ndarray:
    """note_idx_4: (4, n_slots) full NOTE_CLASSES indices → RGB strip."""
    n_courses, n_slots = note_idx_4.shape
    width = n_slots * cell_w
    chart_h = n_courses * cell_h
    chart_img = np.zeros((chart_h, width, 3), dtype=np.uint8)
    for ci in range(n_courses):
        colors = IDX_RGB[note_idx_4[ci]]
        strip = np.repeat(colors[:, None, :], cell_w, axis=1)
        strip = np.repeat(strip[None, :, :, :], cell_h, axis=0)
        strip = strip.reshape(cell_h, width, 3)
        chart_img[ci * cell_h : (ci + 1) * cell_h] = strip
    return chart_img


def align_to_meta(
    meta_times: list[float],
    pred_times: list[float],
    pred_idx: list[int],
    *,
    tol: float = 0.06,
) -> np.ndarray:
    meta_t = np.asarray(meta_times, dtype=np.float64)
    pred_t = np.asarray(pred_times, dtype=np.float64)
    pred_y = np.asarray(pred_idx, dtype=np.int64)
    out = np.zeros(len(meta_t), dtype=np.int64)
    if len(pred_t) == 0:
        return out
    if len(pred_t) == len(meta_t) and np.max(np.abs(pred_t - meta_t)) < tol:
        return pred_y.copy()
    j = np.searchsorted(pred_t, meta_t)
    j = np.clip(j, 0, len(pred_t) - 1)
    for i, t in enumerate(meta_t):
        cands = [int(j[i])]
        if j[i] > 0:
            cands.append(int(j[i]) - 1)
        best = min(cands, key=lambda k: abs(pred_t[k] - t))
        if abs(pred_t[best] - t) <= tol:
            out[i] = int(pred_y[best])
    return out


@torch.no_grad()
def predict_song(
    model,
    cfg,
    ds: V10ChartDataset,
    indices: list[int],
    device: torch.device,
    batch_size: int,
    *,
    presence_threshold: float | None = None,
    gap_s: float = 0.75,
) -> tuple[list[float], list[int]]:
    indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
    tensors = [ds[idx] for idx in indices]
    keys = list(tensors[0].keys())
    stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
    loader = DataLoader(
        TensorDataset(*stacked.values()), batch_size=batch_size, shuffle=False
    )
    thr = float(
        presence_threshold
        if presence_threshold is not None
        else getattr(cfg, "presence_threshold", 0.20)
    )
    chunk_gated: list[list[int]] = []
    chunk_ungated: list[list[int]] = []
    chunk_times: list[list[float]] = []
    offset = 0
    for bt in loader:
        batch = {k: bt[i].to(device) for i, k in enumerate(keys)}
        out = model(batch)
        gated, ungated = decode_slot_predictions(
            out["note_logits"],
            out.get("presence_logits"),
            class_set=cfg.class_set,
            presence_threshold=thr,
            repair=False,
            fill_gaps=False,
            return_ungated=True,
        )
        for j in range(gated.shape[0]):
            idx = indices[offset + j]
            chunk_gated.append(gated[j].tolist())
            chunk_ungated.append(ungated[j].tolist())
            chunk_times.append(ds.chart_times_at(idx).tolist())
        offset += gated.shape[0]
    return stitch_decode_with_gap_fill(
        chunk_gated,
        chunk_ungated,
        chunk_times,
        overlap_slots=0,
        gap_s=gap_s,
        repair=cfg.class_set != "v01",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument(
        "--runs",
        nargs="+",
        default=["t1-v01-normal:v10_t1"],
        help="run_name:pred_key pairs under outputs/v10/",
    )
    ap.add_argument("--default-pred", default="v10_t1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--ckpt-name",
        default="best.pt",
        help="Checkpoint filename under run dir (best.pt / last.pt)",
    )
    ap.add_argument(
        "--keep-lora",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument(
        "--presence-threshold",
        type=float,
        default=0.18,
        help="Override ckpt presence threshold for decode",
    )
    ap.add_argument(
        "--gap-s",
        type=float,
        default=0.75,
        help="Fill REST runs longer than this from ungated argmax",
    )
    cli = ap.parse_args()

    golden = cli.golden_dir
    man_path = golden / "manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    device = torch.device(
        cli.device
        if cli.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    out_root = _ROOT / "workspace/train/outputs/v10"

    for spec in cli.runs:
        run_name, pred_key = spec.split(":", 1)
        ckpt = out_root / run_name / cli.ckpt_name
        if not ckpt.is_file():
            print(f"SKIP missing {ckpt}", flush=True)
            continue
        print(f"=== {run_name}/{cli.ckpt_name} → {pred_key} ===", flush=True)
        model, cfg = load_model_from_checkpoint(ckpt, device)
        model.eval()
        song_ids = [e["id"] for e in manifest]
        # Always request all courses present in ckpt stages
        stages = tuple(cfg.stages)
        ds_kw = v10_dataset_kwargs(cfg, "mmap")
        ds_kw["stages"] = stages
        ds = V10ChartDataset(song_ids, **ds_kw)

        by_song_stage: dict[tuple[str, int], list[int]] = {}
        for i in range(len(ds)):
            key = (ds.song_id_at(i), ds.stage_at(i))
            by_song_stage.setdefault(key, []).append(i)

        for entry in manifest:
            sid = entry["id"]
            uid = entry.get("uuid")
            meta_rel = entry.get("sd_meta", "")
            meta_path = golden / Path(meta_rel).name
            if not uid or not meta_path.is_file():
                print(f"  skip {sid}: no meta/uuid", flush=True)
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_times = meta["chart_times"]
            cell_w = int(meta["cell_w"])
            cell_h = int(meta["cell_h"])
            n_slots = int(meta["n_slots"])
            grid = np.zeros((len(COURSES), n_slots), dtype=np.int64)
            filled = []
            for course in COURSES:
                if course not in stages:
                    continue
                stage_i = STAGE_TO_IDX[course]
                indices = by_song_stage.get((sid, stage_i))
                if not indices:
                    continue
                times, pred_idx = predict_song(
                    model,
                    cfg,
                    ds,
                    indices,
                    device,
                    cli.batch_size,
                    presence_threshold=cli.presence_threshold,
                    gap_s=cli.gap_s,
                )
                row = align_to_meta(meta_times, times, pred_idx)
                if len(row) != n_slots:
                    row = row[:n_slots]
                    if len(row) < n_slots:
                        row = np.pad(row, (0, n_slots - len(row)))
                grid[COURSES.index(course)] = row
                filled.append(f"{course}:{int((row > 0).sum())}")
            chart_img = render_chart_strip(grid, cell_w=cell_w, cell_h=cell_h)
            out_name = f"{uid}_sd_pred_{pred_key}.png"
            save_png(golden / out_name, chart_img)
            preds = entry.setdefault("sd_preds", {})
            if not cli.keep_lora:
                # drop non-v10_* keys only when writing first run of this export
                pass
            preds[pred_key] = f"golden/{out_name}"
            print(f"  {sid}: {' '.join(filled)} → {out_name}", flush=True)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # After all runs: drop legacy (SD / e*) unless keep_lora; always keep v10_t*
    written = set()
    for spec in cli.runs:
        if ":" in spec:
            written.add(spec.split(":", 1)[1])
    for entry in manifest:
        preds = entry.get("sd_preds") or {}
        if cli.keep_lora:
            entry["sd_preds"] = {
                k: v
                for k, v in preds.items()
                if k in written or not k.startswith("v10_")
            }
        else:
            entry["sd_preds"] = {
                k: v
                for k, v in preds.items()
                if k in written or k.startswith("v10_t")
            }

    for entry in manifest:
        preds = entry.get("sd_preds") or {}
        if cli.default_pred in preds:
            entry["sd_pred_default"] = cli.default_pred
        elif preds:
            # prefer highest tN (t15d > t15 via suffix tie-break)
            def _tkey(k: str) -> tuple[int, str]:
                rest = k.replace("v10_t", "", 1)
                num = ""
                i = 0
                while i < len(rest) and rest[i].isdigit():
                    num += rest[i]
                    i += 1
                return (int(num) if num else 0, rest[len(num) :])

            tkeys = sorted(
                (k for k in preds if k.startswith("v10_t")),
                key=_tkey,
            )
            entry["sd_pred_default"] = tkeys[-1] if tkeys else sorted(preds.keys())[-1]

    man_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"updated {man_path}", flush=True)
    keys = sorted({k for e in manifest for k in (e.get("sd_preds") or {})})
    print(f"pred keys: {keys}", flush=True)


if __name__ == "__main__":
    main()
