"""Validation metrics for chart model (M2)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .constants import STAGE_TO_IDX
from .dataset import build_song_chunk_samples, load_unified_index
from .metrics import onset_f1, slots_to_events, unified_events_to_chart
from .model import CascadeGridModel


def _sample_batch_tensors(samples) -> list[dict[str, torch.Tensor]]:
    items: list[dict[str, torch.Tensor]] = []
    for s in samples:
        items.append(
            {
                "mel": torch.from_numpy(s.mel),
                "slot_mel": torch.from_numpy(s.slot_mel),
                "slot_onset": torch.from_numpy(s.slot_onset),
                "slot_beat_idx": torch.from_numpy(s.slot_beat_idx),
                "position_frac": torch.tensor(s.position_frac, dtype=torch.float32),
                "style_vec": torch.from_numpy(s.style_vec),
                "section_id": torch.tensor(s.section_id, dtype=torch.long),
                "stage": torch.tensor(s.stage, dtype=torch.long),
                "condition_mask": torch.from_numpy(s.condition_mask),
                "condition_types": torch.from_numpy(s.condition_types),
                "note_labels": torch.from_numpy(s.note_labels),
                "gogo_labels": torch.from_numpy(s.gogo_labels),
                "scroll_labels": torch.from_numpy(s.scroll_labels),
            }
        )
    return items


@torch.no_grad()
def eval_onset_f1_from_dataset(
    model: CascadeGridModel,
    dataset,
    unified: dict[str, dict],
    *,
    difficulty: str = "Normal",
    device: torch.device,
    batch_size: int = 64,
    collapse: bool = True,
    type_aware: bool = True,
) -> dict:
    """Fast onset F1 using prebuilt ChartChunkDataset samples (no audio reload)."""
    model.eval()
    stage_idx = STAGE_TO_IDX[difficulty]

    by_song: dict[str, list[int]] = {}
    if hasattr(dataset, "storage") and dataset.storage == "mmap":
        for i in range(len(dataset)):
            if dataset.stage_at(i) != stage_idx:
                continue
            by_song.setdefault(dataset.song_id_at(i), []).append(i)
    else:
        for i, s in enumerate(dataset.samples):
            if s.stage != stage_idx:
                continue
            by_song.setdefault(s.song_id, []).append(i)

    per_song: dict[str, dict] = {}
    totals = {"tp": 0, "fp": 0, "fn": 0}

    for sid, indices in by_song.items():
        rec = unified.get(sid)
        if rec is None:
            continue
        tensors = [dataset[idx] for idx in indices]
        keys = list(tensors[0].keys())
        stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
        ds = TensorDataset(*stacked.values())
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

        pred_idx: list[int] = []
        chart_times: list[float] = []
        offset = 0
        for batch_tuple in loader:
            batch = {
                k: batch_tuple[i].to(device) for i, k in enumerate(keys)
            }
            out = model(batch)
            pred = out["note_logits"].argmax(dim=-1).cpu().numpy()
            bs = pred.shape[0]
            for j in range(bs):
                idx = indices[offset + j]
                chart_times.extend(dataset.chart_times_at(idx).tolist())
                pred_idx.extend(pred[j].tolist())
            offset += bs

        pred_events = slots_to_events(chart_times, pred_idx, collapse=collapse)
        gt_events = unified_events_to_chart(
            rec["difficulties"][difficulty]["events"], collapse=collapse
        )
        m = onset_f1(pred_events, gt_events, type_aware=type_aware)
        per_song[sid] = m
        totals["tp"] += m["tp"]
        totals["fp"] += m["fp"]
        totals["fn"] += m["fn"]

    prec = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    rec = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "difficulty": difficulty,
        "n_songs": len(per_song),
        "macro_f1": f1,
        "precision": prec,
        "recall": rec,
        "per_song": per_song,
    }


@torch.no_grad()
def eval_onset_f1(
    model: CascadeGridModel,
    song_ids: list[str],
    *,
    difficulty: str = "Normal",
    root: Path | None = None,
    device: torch.device,
    batch_size: int = 64,
    collapse: bool = True,
    type_aware: bool = True,
) -> dict:
    model.eval()
    root = root or Path(__file__).resolve().parents[2]
    unified = load_unified_index()
    stage_idx = STAGE_TO_IDX[difficulty]

    per_song: dict[str, dict] = {}
    totals = {"tp": 0, "fp": 0, "fn": 0}

    for sid in song_ids:
        rec = unified.get(sid)
        if rec is None:
            continue
        samples = [
            s
            for s in build_song_chunk_samples(rec, root)
            if s.stage == stage_idx
        ]
        if not samples:
            continue

        tensors = _sample_batch_tensors(samples)
        keys = list(tensors[0].keys())
        stacked = {k: torch.stack([t[k] for t in tensors]) for k in keys}
        ds = TensorDataset(*stacked.values())
        key_order = keys
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

        pred_idx: list[int] = []
        chart_times: list[float] = []
        offset = 0
        for batch_tuple in loader:
            batch = {k: batch_tuple[i].to(device) for i, k in enumerate(key_order)}
            out = model(batch)
            pred = out["note_logits"].argmax(dim=-1).cpu().numpy()
            bs = pred.shape[0]
            for i in range(bs):
                s = samples[offset + i]
                chart_times.extend(s.chart_times.tolist())
                pred_idx.extend(pred[i].tolist())
            offset += bs

        pred_events = slots_to_events(chart_times, pred_idx, collapse=collapse)
        gt_events = unified_events_to_chart(
            rec["difficulties"][difficulty]["events"], collapse=collapse
        )
        m = onset_f1(pred_events, gt_events, type_aware=type_aware)
        per_song[sid] = m
        totals["tp"] += m["tp"]
        totals["fp"] += m["fp"]
        totals["fn"] += m["fn"]

    prec = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    rec = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    return {
        "difficulty": difficulty,
        "n_songs": len(per_song),
        "macro_f1": f1,
        "precision": prec,
        "recall": rec,
        "per_song": per_song,
    }


@torch.no_grad()
def eval_dataset_slot_acc(
    model: CascadeGridModel,
    dataset,
    device: torch.device,
    *,
    stage: int | None = None,
    batch_size: int = 64,
) -> float:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch)
        pred = out["note_logits"].argmax(dim=-1)
        gt = batch["note_labels"]
        if stage is not None:
            mask = batch["stage"] == stage
            if not mask.any():
                continue
            pred = pred[mask]
            gt = gt[mask]
        correct += int((pred == gt).sum().item())
        total += gt.numel()
    return correct / max(total, 1)
