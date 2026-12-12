"""Full-song prediction and metrics, with baselines that need no training.

Metrics per (song, course), then averaged:
  f1_05   presence F1 with threshold 0.5
  f1_k    presence F1 when picking the top-K slots, K = number of GT hits
          (density given — isolates *where* notes go from *how many*)
  type_acc DON/KA accuracy on slots that are hits in both GT and top-K prediction
  ka_pred / ka_gt  share of KA among predicted / GT hits

Baselines on the same top-K protocol:
  onset   spectral-flux onset strength at the slot (pure audio, no learning)
  prior   P(hit | course, position in beat, beat in bar) from train charts (pure rhythm, no audio)
  type: all-DON accuracy = GT DON share (type_acc must beat this)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .data import COURSES, onset_curve
from .dataset import Item, SongStore, make_window


@torch.no_grad()
def predict_song(model, store: SongStore, item: Item, device: torch.device, window: int = 256, stride: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows with overlap; each slot takes the prediction from the window where it is most central."""
    n = len(store.grid(item.key)["labels"][item.course])
    p_hit = np.zeros(n, dtype=np.float32)
    p_ka = np.zeros(n, dtype=np.float32)
    best_dist = np.full(n, np.inf)
    starts = list(range(0, max(1, n - window + 1), stride))
    if starts[-1] + window < n:
        starts.append(max(0, n - window))
    for s0 in starts:
        s1 = min(n, s0 + window)
        w = make_window(store, item, s0, s1)
        batch = {k: v.unsqueeze(0).to(device) for k, v in w.items()}
        batch["course"] = w["course"].view(1).to(device)
        batch["slot_mask"] = torch.ones(1, s1 - s0, dtype=torch.bool, device=device)
        out = model(batch)
        ph = torch.sigmoid(out["presence"][0].float()).cpu().numpy()
        pk = torch.softmax(out["type"][0].float(), -1)[:, 1].cpu().numpy()
        center = (s0 + s1 - 1) / 2.0
        dist = np.abs(np.arange(s0, s1) - center)
        take = dist < best_dist[s0:s1]
        idx = np.arange(s0, s1)[take]
        p_hit[idx], p_ka[idx], best_dist[idx] = ph[take], pk[take], dist[take]
    return p_hit, p_ka


def _f1(pred: np.ndarray, gt: np.ndarray) -> float:
    tp = float((pred & gt).sum())
    if tp == 0:
        return 0.0
    prec, rec = tp / pred.sum(), tp / gt.sum()
    return 2 * prec * rec / (prec + rec)


def topk_mask(score: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    s = np.where(valid, score, -np.inf)
    out = np.zeros(len(s), dtype=bool)
    if k > 0:
        out[np.argsort(-s, kind="stable")[:k]] = True
    return out & valid


def song_metrics(labels: np.ndarray, p_hit: np.ndarray, p_ka: np.ndarray) -> dict[str, float]:
    valid = labels >= 0
    gt = labels > 0
    k = int(gt.sum())
    pred_k = topk_mask(p_hit, valid, k)
    pred_05 = (p_hit > 0.5) & valid
    both = pred_k & gt
    ka_pred = p_ka > 0.5
    return {
        "f1_05": _f1(pred_05, gt),
        "f1_k": _f1(pred_k, gt),
        "density_ratio_05": float(pred_05.sum() / max(k, 1)),
        "type_acc": float((ka_pred[both] == (labels[both] == 2)).mean()) if both.any() else float("nan"),
        "don_share_gt": float((labels[gt] == 1).mean()) if k else float("nan"),
        "ka_gt": float((labels[gt] == 2).mean()) if k else float("nan"),
        "ka_pred": float(ka_pred[pred_k].mean()) if pred_k.any() else float("nan"),
    }


class PriorBaseline:
    """P(hit | course, subdiv, beat) counted on train items."""

    def __init__(self, store: SongStore, items: list[Item]) -> None:
        hits = np.zeros((len(COURSES), 4, 4))
        tot = np.zeros((len(COURSES), 4, 4))
        for it in items:
            g = store.grid(it.key)
            lab = g["labels"][it.course]
            v = lab >= 0
            np.add.at(tot[it.course], (g["subdiv"][v], g["beat"][v]), 1)
            np.add.at(hits[it.course], (g["subdiv"][v], g["beat"][v]), (lab[v] > 0).astype(float))
        self.p = hits / np.maximum(tot, 1)

    def score(self, store: SongStore, item: Item) -> np.ndarray:
        g = store.grid(item.key)
        rng = np.random.default_rng(0)
        return self.p[item.course, g["subdiv"], g["beat"]] + 1e-6 * rng.random(len(g["subdiv"]))


def onset_score(store: SongStore, item: Item, radius: int = 2) -> np.ndarray:
    mel = np.asarray(store.mel(item.key), dtype=np.float32)
    o = onset_curve(mel)
    f = store.grid(item.key)["frames"].astype(np.int64)
    idx = np.clip(f[:, None] + np.arange(-radius, radius + 1)[None], 0, len(o) - 1)
    return o[idx].max(axis=1)


def _aggregate(per: list[tuple[int, dict[str, float]]]) -> dict:
    by_course: dict[str, list[dict]] = defaultdict(list)
    for ci, m in per:
        by_course[COURSES[ci]].append(m)
        by_course["all"].append(m)
    return {
        c: {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]} | {"n": len(ms)}
        for c, ms in by_course.items()
    }


def evaluate(model, store: SongStore, items: list[Item], device: torch.device, prior: PriorBaseline | None = None, window: int = 256) -> dict:
    """Returns {"model": {...}, "onset": {...}, "prior": {...}} keyed by course + "all"."""
    was_training = model.training
    model.eval()
    res: dict[str, list] = {"model": [], "onset": [], "prior": []}
    for it in items:
        labels = store.grid(it.key)["labels"][it.course]
        p_hit, p_ka = predict_song(model, store, it, device, window=window, stride=window // 2)
        res["model"].append((it.course, song_metrics(labels, p_hit, p_ka)))
        res["onset"].append((it.course, song_metrics(labels, onset_score(store, it), np.zeros_like(p_ka))))
        if prior is not None:
            res["prior"].append((it.course, song_metrics(labels, prior.score(store, it), np.zeros_like(p_ka))))
    model.train(was_training)
    return {k: _aggregate(v) for k, v in res.items() if v}
