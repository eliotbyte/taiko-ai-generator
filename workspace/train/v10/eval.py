"""v10 slot-classifier eval: macro-F1 (no REST), per-class recall, golden chunk F1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from train.constants import NOTE_CLASSES, OVERLAP_SLOTS, STAGE_TO_IDX, STAGES
from train.dataset import load_unified_index
from train.grid import stitch_overlap_predictions
from train.metrics import onset_f1, slots_to_events, unified_events_to_chart
from train.songs import load_golden_ids
from train.v01_labels import V01_NOTE_CLASSES, V01_TO_FULL
from train.v04_labels import V04_NOTE_CLASSES, V04_TO_FULL

from .chart_metrics import (
    _count_roll_spans,
    aggregate_chart_scores,
    chart_score,
    format_chart_score,
)
from .config import ExperimentConfig
from .dataset import V10ChartDataset, v10_dataset_kwargs
from .model import TaikoSlotModelV10
from .roll_grammar import decode_slot_predictions, stitch_decode_with_gap_fill


def class_names(class_set: str) -> tuple[str, ...]:
    if class_set == "v01":
        return V01_NOTE_CLASSES
    if class_set == "v04":
        return V04_NOTE_CLASSES
    return NOTE_CLASSES


def labels_to_full(pred: np.ndarray, class_set: str) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.int64)
    if class_set == "v01":
        return V01_TO_FULL[pred]
    if class_set == "v04":
        return V04_TO_FULL[pred]
    return pred


def confusion_matrix(
    pred: np.ndarray, gt: np.ndarray, n_classes: int
) -> np.ndarray:
    pred = pred.reshape(-1).astype(np.int64, copy=False)
    gt = gt.reshape(-1).astype(np.int64, copy=False)
    mask = (pred >= 0) & (pred < n_classes) & (gt >= 0) & (gt < n_classes)
    pred = pred[mask]
    gt = gt[mask]
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (gt, pred), 1)
    return cm


def per_class_recall(cm: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, name in enumerate(names):
        denom = int(cm[i].sum())
        out[name] = float(cm[i, i] / denom) if denom else 0.0
    return out


def macro_f1_ignore_rest(cm: np.ndarray, *, rest_idx: int = 0) -> float:
    f1s: list[float] = []
    for c in range(cm.shape[0]):
        if c == rest_idx:
            continue
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def slot_accuracy(cm: np.ndarray) -> float:
    total = int(cm.sum())
    if total == 0:
        return 0.0
    return float(np.trace(cm) / total)


def metrics_from_cm(cm: np.ndarray, class_set: str) -> dict:
    names = class_names(class_set)
    return {
        "slot_acc": slot_accuracy(cm),
        "macro_f1_no_rest": macro_f1_ignore_rest(cm, rest_idx=0),
        "per_class_recall": per_class_recall(cm, names),
        "confusion": cm.tolist(),
        "n_classes": len(names),
    }


@torch.no_grad()
def eval_v10_dataset(
    model: TaikoSlotModelV10,
    dataset: V10ChartDataset,
    device: torch.device,
    *,
    class_set: str,
    batch_size: int = 128,
    stage: int | None = None,
    max_batches: int | None = None,
) -> dict:
    model.eval()
    n_classes = len(class_names(class_set))
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = model(batch)
        pred = out["note_logits"].argmax(dim=-1)
        gt = batch["note_labels"]
        if stage is not None:
            mask = batch["stage"] == stage
            if not mask.any():
                continue
            pred = pred[mask]
            gt = gt[mask]
        cm += confusion_matrix(
            pred.detach().cpu().numpy(),
            gt.detach().cpu().numpy(),
            n_classes,
        )
    return metrics_from_cm(cm, class_set)


@torch.no_grad()
def eval_chart_score(
    model: TaikoSlotModelV10,
    device: torch.device,
    cfg: ExperimentConfig,
    *,
    song_ids: list[str] | None = None,
    difficulty: str = "Normal",
    storage: str = "mmap",
    batch_size: int = 64,
    limit: int | None = None,
) -> dict:
    """Stitched song-level chart_score on given songs (default: golden)."""
    unified = load_unified_index()
    ids = sorted(song_ids or load_golden_ids())
    if limit is not None:
        ids = ids[: max(0, int(limit))]
    if not ids:
        return aggregate_chart_scores({})

    ds = V10ChartDataset(ids, **v10_dataset_kwargs(cfg, storage))
    model.eval()
    stage_idx = STAGE_TO_IDX[difficulty]

    by_song: dict[str, list[int]] = {}
    for i in range(len(ds)):
        if ds.stage_at(i) != stage_idx:
            continue
        by_song.setdefault(ds.song_id_at(i), []).append(i)

    per_song: dict[str, dict] = {}
    collapse_onset = cfg.class_set == "v01"

    for sid, indices in by_song.items():
        rec = unified.get(sid)
        if rec is None or difficulty not in rec.get("difficulties", {}):
            continue
        indices = sorted(indices, key=lambda i: ds.chunk_idx_at(i))
        tensors = [ds[idx] for idx in indices]
        keys = list(tensors[0].keys())
        stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
        loader = DataLoader(
            TensorDataset(*stacked.values()),
            batch_size=batch_size,
            shuffle=False,
        )
        chunk_gated: list[list[int]] = []
        chunk_ungated: list[list[int]] = []
        chunk_gt: list[list[int]] = []
        chunk_times: list[list[float]] = []
        offset = 0
        thr = float(getattr(cfg, "presence_threshold", 0.20))
        for batch_tuple in loader:
            batch = {
                k: batch_tuple[i].to(device) for i, k in enumerate(keys)
            }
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
            bs = gated.shape[0]
            for j in range(bs):
                idx = indices[offset + j]
                chunk_gated.append(gated[j].tolist())
                chunk_ungated.append(ungated[j].tolist())
                chunk_gt.append(ds.full_note_labels_at(idx).tolist())
                chunk_times.append(ds.chart_times_at(idx).tolist())
            offset += bs

        chart_times, pred_idx = stitch_decode_with_gap_fill(
            chunk_gated,
            chunk_ungated,
            chunk_times,
            overlap_slots=0,
            gap_s=0.75,
            repair=cfg.class_set != "v01",
        )
        gt_idx = stitch_overlap_predictions(chunk_gt, overlap_slots=0)
        m = chart_score(
            chart_times,
            pred_idx,
            gt_idx,
            difficulty=difficulty,
            collapse_onset=collapse_onset,
        )
        m["pred_roll_spans"] = _count_roll_spans(np.asarray(pred_idx, dtype=np.int64))
        # legacy onset F1 vs unified events (export-style)
        pred_events = slots_to_events(
            chart_times, pred_idx, collapse=collapse_onset
        )
        gt_events = unified_events_to_chart(
            rec["difficulties"][difficulty]["events"], collapse=collapse_onset
        )
        onset = onset_f1(pred_events, gt_events, type_aware=True)
        m["golden_onset_f1"] = float(onset["f1"])
        m["tp"] = onset["tp"]
        m["fp"] = onset["fp"]
        m["fn"] = onset["fn"]
        per_song[sid] = m

    agg = aggregate_chart_scores(per_song)
    # micro-averaged legacy golden_f1 for backwards compat
    tp = sum(int(s.get("tp", 0)) for s in per_song.values())
    fp = sum(int(s.get("fp", 0)) for s in per_song.values())
    fn = sum(int(s.get("fn", 0)) for s in per_song.values())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    agg["golden_f1"] = f1
    agg["precision"] = prec
    agg["recall"] = rec
    agg["totals"] = {"tp": tp, "fp": fp, "fn": fn}
    agg["pred_roll_spans"] = sum(
        int(s.get("pred_roll_spans", 0)) for s in per_song.values()
    )
    agg["difficulty"] = difficulty
    agg["class_set"] = cfg.class_set
    agg["stages"] = list(cfg.stages)
    return agg


@torch.no_grad()
def eval_golden_v10(
    model: TaikoSlotModelV10,
    device: torch.device,
    cfg: ExperimentConfig,
    *,
    golden_ids: list[str] | None = None,
    difficulty: str | None = None,
    storage: str = "mmap",
    batch_size: int = 64,
    limit: int | None = None,
) -> dict:
    """Golden chart_score averaged over cfg.stages (or single difficulty)."""
    stages = (difficulty,) if difficulty else tuple(cfg.stages)
    if len(stages) == 1:
        agg = eval_chart_score(
            model,
            device,
            cfg,
            song_ids=golden_ids,
            difficulty=stages[0],
            storage=storage,
            batch_size=batch_size,
            limit=limit,
        )
        agg["per_stage"] = {stages[0]: {"chart_score": agg.get("chart_score")}}
        return agg

    per_stage: dict[str, dict] = {}
    for stage_name in stages:
        per_stage[stage_name] = eval_chart_score(
            model,
            device,
            cfg,
            song_ids=golden_ids,
            difficulty=stage_name,
            storage=storage,
            batch_size=batch_size,
            limit=limit,
        )

    # mean of per-stage chart components
    keys = (
        "chart_score",
        "presence_f1",
        "type_macro_f1",
        "roll_integrity",
        "onset_f1",
        "composition_gate",
        "golden_f1",
        "precision",
        "recall",
    )
    agg: dict = {k: 0.0 for k in keys}
    n = 0
    pred_roll_spans = 0
    for stage_name, m in per_stage.items():
        if not m or m.get("n_songs", 0) == 0:
            continue
        n += 1
        for k in keys:
            agg[k] += float(m.get(k, 0.0) or 0.0)
        pred_roll_spans += int(m.get("pred_roll_spans", 0) or 0)
    if n:
        for k in keys:
            agg[k] /= n
    agg["pred_roll_spans"] = pred_roll_spans
    agg["per_stage"] = {
        s: {"chart_score": per_stage[s].get("chart_score"), "n_songs": per_stage[s].get("n_songs")}
        for s in per_stage
    }
    agg["n_songs"] = int(
        np.mean([per_stage[s].get("n_songs", 0) for s in per_stage]) if per_stage else 0
    )
    agg["class_set"] = cfg.class_set
    agg["stages"] = list(stages)
    return agg


def eval_type_macro_f1_val(
    model: TaikoSlotModelV10,
    dataset: V10ChartDataset,
    device: torch.device,
    *,
    class_set: str,
    batch_size: int = 128,
    stage: int | None = None,
    max_batches: int | None = None,
) -> float:
    """Chunk-level type_macro_f1 (v04 remap) for --skip-golden fallback."""
    model.eval()
    pred_all: list[np.ndarray] = []
    gt_all: list[np.ndarray] = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = model(batch)
        pred = out["note_logits"].argmax(dim=-1)
        gt = batch["note_labels"]
        if stage is not None:
            mask = batch["stage"] == stage
            if not mask.any():
                continue
            pred = pred[mask]
            gt = gt[mask]
        pred_np = labels_to_full(pred.detach().cpu().numpy(), class_set).reshape(-1)
        # gt from dataset is class_set-remapped; map to full then type_macro
        gt_np = labels_to_full(gt.detach().cpu().numpy(), class_set).reshape(-1)
        pred_all.append(pred_np)
        gt_all.append(gt_np)
    if not pred_all:
        return 0.0
    from .chart_metrics import type_macro_f1 as _tmf1

    return float(_tmf1(np.concatenate(pred_all), np.concatenate(gt_all)))


def eval_per_stage(
    model: TaikoSlotModelV10,
    dataset: V10ChartDataset,
    device: torch.device,
    *,
    class_set: str,
    stages: tuple[str, ...],
    batch_size: int = 128,
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for stage_name in stages:
        m = eval_v10_dataset(
            model,
            dataset,
            device,
            class_set=class_set,
            batch_size=batch_size,
            stage=STAGE_TO_IDX[stage_name],
        )
        out[stage_name] = m
    return out


def load_model_from_checkpoint(
    path: Path, device: torch.device
) -> tuple[TaikoSlotModelV10, ExperimentConfig]:
    """Load ckpt; tolerate WindowsPath pickled on Linux (Docker)."""
    import pathlib
    import sys

    # Host-trained ckpts may embed WindowsPath in pickled config.
    if sys.platform != "win32":
        pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc, assignment]

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg_path = path.parent / "config.json"
    # Prefer sidecar JSON (portable paths) when present.
    if cfg_path.is_file():
        cfg = ExperimentConfig.load(cfg_path)
    else:
        cfg = ckpt.get("config")
        if cfg is None:
            raise ValueError(f"no config in checkpoint or {cfg_path}")
        if isinstance(cfg, dict):
            cfg = ExperimentConfig(
                **{
                    **cfg,
                    "out_dir": Path(cfg["out_dir"]),
                    "stages": tuple(cfg["stages"]),
                }
            )
    cfg.out_dir = path.parent.resolve()
    model = TaikoSlotModelV10(cfg).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        import warnings

        warnings.warn(
            f"ckpt load non-strict missing={list(missing)[:5]} "
            f"unexpected={list(unexpected)[:5]}"
        )
    return model, cfg


def format_metrics(m: dict) -> str:
    recalls = m.get("per_class_recall") or {}
    top = " ".join(f"{k}={v:.2f}" for k, v in list(recalls.items())[:4])
    return (
        f"slot_acc={m.get('slot_acc', 0):.3f} "
        f"macro_f1={m.get('macro_f1_no_rest', 0):.3f} {top}"
    )


if __name__ == "__main__":
    import argparse
    import sys

    _root = Path(__file__).resolve().parents[3]
    _ws = _root / "workspace"
    if str(_ws) not in sys.path:
        sys.path.insert(0, str(_ws))

    ap = argparse.ArgumentParser(description="v10 eval")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--storage", choices=("mmap", "ram"), default="mmap")
    ap.add_argument("--limit-songs", type=int, default=None)
    ap.add_argument("--golden-limit", type=int, default=None)
    ap.add_argument("--skip-golden", action="store_true")
    ap.add_argument("--no-context-filter", action="store_true")
    cli = ap.parse_args()

    dev = torch.device("cuda" if cli.device == "auto" and torch.cuda.is_available() else cli.device if cli.device != "auto" else "cpu")
    model, cfg = load_model_from_checkpoint(cli.checkpoint, dev)

    from train.songs import select_m3_songs

    val_ids = select_m3_songs(split="val", require_context=not cli.no_context_filter)
    if cli.limit_songs:
        val_ids = val_ids[: cli.limit_songs]
    val_ds = V10ChartDataset(val_ids, **v10_dataset_kwargs(cfg, cli.storage))
    m = eval_v10_dataset(model, val_ds, dev, class_set=cfg.class_set, batch_size=cli.batch_size)
    print(format_metrics(m), flush=True)
    if not cli.skip_golden:
        g = eval_golden_v10(
            model, dev, cfg, storage=cli.storage, batch_size=cli.batch_size, limit=cli.golden_limit
        )
        print(
            f"{format_chart_score(g)} golden_f1={g['golden_f1']:.3f} n={g['n_songs']}",
            flush=True,
        )
