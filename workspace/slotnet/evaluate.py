"""Full-song prediction and metrics, with baselines that need no training.

Events = any non-REST tick (hits, roll/balloon starts, END). Metrics per (song, course), averaged:
  f1_k      event F1 when picking the top-K ticks, K = number of GT events
            (density given — isolates *where* notes go from *how many*); exact tick match
  f1_k_tol  same, a ±1 tick (1/48 note) miss still counts
  f1_05     event F1 with threshold 0.5 (model only); dens_05 = predicted / GT count
  type_acc  9-way class accuracy on ticks that are events in both GT and top-K prediction
            (type_major = accuracy of always predicting that song's most common class)
  color_acc DON-vs-KA accuracy on ticks that are hits in both (big or not)
            (color_major = always the song's majority colour)
  ka_pred / ka_gt   share of KA-coloured among predicted / GT hits

Baselines on the same top-K protocol:
  onset   spectral-flux onset strength at the tick (pure audio, no learning)
  prior   P(event | course, position in beat, beat in bar) from train charts (pure rhythm)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .data import COURSES, MAX_BEAT, TICKS_PER_BEAT, onset_curve
from .dataset import Item, SongStore, make_window
from .net import MASK

_HIT = np.array([False, True, True, True, True, False, False, False, False, False])
_KA = np.array([False, False, True, False, True, False, False, False, False, False])


@torch.no_grad()
def predict_song(model, store: SongStore, item: Item, device: torch.device, window: int = 768, stride: int = 384) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows with overlap; each tick takes the prediction from the window where it is
    most central. Returns p_event [N] and p_type [N, 9] (class = index + 1)."""
    n = len(store.arr(item, "labels"))
    p_ev = np.zeros(n, dtype=np.float32)
    p_ty = np.zeros((n, model.type_head.out_features), dtype=np.float32)
    best = np.full(n, np.inf)
    s0 = 0
    while True:
        s1 = min(n, s0 + window)
        w = make_window(store, item, s0, s1)
        batch = {k: v.unsqueeze(0).to(device) for k, v in w.items()}
        batch["course"] = w["course"].view(1).to(device)
        batch["level"] = w["level"].view(1).to(device)
        batch["slot_mask"] = torch.ones(1, s1 - s0, dtype=torch.bool, device=device)
        if getattr(model.cfg, "masked", False):
            batch["label_in"] = torch.full((1, s1 - s0), MASK, dtype=torch.long, device=device)
        out = model(batch)
        pe = torch.sigmoid(out["presence"][0].float()).cpu().numpy()
        pt = torch.softmax(out["type"][0].float(), -1).cpu().numpy()
        center = (s0 + s1 - 1) / 2.0
        dist = np.abs(np.arange(s0, s1) - center)
        take = dist < best[s0:s1]
        idx = np.arange(s0, s1)[take]
        p_ev[idx], p_ty[idx], best[idx] = pe[take], pt[take], dist[take]
        if s1 >= n:
            break
        s0 += stride
    return p_ev, p_ty


def _density_bias(p: np.ndarray) -> float:
    """Logit shift so that thresholding at 0.5 keeps sum(p) events — the model's own expected
    count. Iterative decoding otherwise commits the (confident) rests first and ends sparse."""
    k = int(round(float(p.sum())))
    if k <= 0:
        return 0.0
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    kth = np.sort(logit)[::-1][min(k, len(p)) - 1]
    return float(-kth + 1e-4)


_KA_T = _KA[1:]  # KA-coloured among type-head outputs (class - 1)


def _ka_bias(pt: np.ndarray) -> float:
    """Shift added to the KA-class log-probs so the share of KA among argmax types equals the
    model's expected KA share (argmax alone is biased to the majority colour, DON)."""
    if len(pt) == 0:
        return 0.0
    target = float(pt[:, _KA_T].sum(1).mean())
    lp = np.log(np.clip(pt, 1e-9, 1))
    best, best_err = 0.0, np.inf
    for b in np.linspace(-1.0, 3.0, 81):
        share = float(_KA_T[(lp + b * _KA_T).argmax(1)].mean())
        if abs(share - target) < best_err:
            best, best_err = float(b), abs(share - target)
    return best


@torch.no_grad()
def decode_song(model, store: SongStore, item: Item, device: torch.device, window: int = 768, stride: int = 384, n_iter: int = 8, calibrate: bool = True, hybrid: bool = True, ka_calibrate: bool = False, temperature: float = 0.0, seed: int = 0, calib: str = "global") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iterative (MaskGIT) decoding for a masked model, windows left to right. In each window the
    ticks decided by earlier windows are given as input; the rest start as MASK and over n_iter
    passes the most confident decisions are committed (cosine schedule). Only the first `stride`
    ticks of a window are kept (except the last), the rest is redone with more left context.

    Returns decoded labels [N] (0..9) and, as recorded at commit time, p_event [N] and p_type [N, 9]."""
    """temperature > 0: sample each tick's choice from the (calibrated) joint distribution and rank
    commits by log-prob + annealed Gumbel noise (MaskGIT); 0 = argmax."""
    rng = np.random.default_rng(seed)
    n = len(store.arr(item, "labels"))
    dec = np.full(n, -1, dtype=np.int64)
    p_ev = np.zeros(n, dtype=np.float32)
    p_ty = np.zeros((n, model.type_head.out_features), dtype=np.float32)
    s0 = 0
    while s0 < n:
        s1 = min(n, s0 + window)
        keep_to = n if s1 >= n else s0 + stride
        w = make_window(store, item, s0, s1)
        batch = {k: v.unsqueeze(0).to(device) for k, v in w.items()}
        batch["course"] = w["course"].view(1).to(device)
        batch["level"] = w["level"].view(1).to(device)
        batch["slot_mask"] = torch.ones(1, s1 - s0, dtype=torch.bool, device=device)
        known = dec[s0:s1].copy()
        todo = np.flatnonzero(known < 0)
        total = len(todo)
        bias = None
        ka_b = 0.0
        if hybrid and len(todo):
            # where: one calibrated pass with all undecided ticks masked; rests become known input
            batch["label_in"] = torch.from_numpy(np.where(known >= 0, known, MASK)).unsqueeze(0).to(device)
            out = model(batch)
            logit = out["presence"][0].float()
            bias = _density_bias(torch.sigmoid(logit).cpu().numpy()[todo]) if calibrate else 0.0
            pe0 = torch.sigmoid(logit + bias).cpu().numpy()
            if calibrate and calib != "global":
                # keep round(sum p) events inside each group of ticks: per position-in-beat group
                # ("group") or per group within each 48-tick block ("block")
                p_raw = torch.sigmoid(logit).cpu().numpy()
                grp = _POS_GROUP[w["pos"].numpy()]
                if calib == "block":
                    grp = grp + 5 * (np.arange(s1 - s0) // 48)
                keep = np.zeros(s1 - s0, dtype=bool)
                for gv in np.unique(grp[todo]):
                    ix = todo[grp[todo] == gv]
                    k = int(np.floor(p_raw[ix].sum() + rng.random()))  # stochastic rounding
                    if k > 0:
                        keep[ix[np.argsort(-p_raw[ix], kind="stable")[:k]]] = True
                pe0 = np.where(keep, np.maximum(p_raw, 0.5 + 1e-6), np.minimum(p_raw, 0.5))
            rest = todo[pe0[todo] <= 0.5]
            known[rest] = 0
            p_ev[s0 + rest] = pe0[rest]
            p_ty[s0 + rest] = torch.softmax(out["type"][0].float(), -1).cpu().numpy()[rest]
            todo = todo[pe0[todo] > 0.5]
            total = len(todo)
            if ka_calibrate:  # off: forcing the KA share turns uncertain colours into coin flips (val color 0.72 -> 0.53)
                ka_b = _ka_bias(torch.softmax(out["type"][0].float(), -1).cpu().numpy()[todo])
        for it in range(n_iter):
            if not len(todo):
                break
            lab_in = np.where(known >= 0, known, MASK)
            batch["label_in"] = torch.from_numpy(lab_in).unsqueeze(0).to(device)
            out = model(batch)
            logit = out["presence"][0].float()
            if bias is None:
                bias = _density_bias(torch.sigmoid(logit).cpu().numpy()[todo]) if calibrate else 0.0
            pe = torch.sigmoid(logit + bias).cpu().numpy()
            pt = torch.softmax(out["type"][0].float(), -1).cpu().numpy()
            # joint distribution over REST + 9 classes; confidence = its max
            if hybrid:  # what: event ticks only, most confident type first
                adj = np.log(np.clip(pt, 1e-9, 1)) + ka_b * _KA_T
                choice, conf = adj.argmax(1) + 1, adj.max(1)
            else:
                joint = np.concatenate([(1 - pe)[:, None], pe[:, None] * pt], axis=1)
                if temperature > 0:
                    lj = np.log(np.clip(joint, 1e-9, 1)) / temperature
                    g = rng.gumbel(size=lj.shape)
                    choice = (lj + g).argmax(1)
                    lp = np.log(np.clip(joint[np.arange(len(choice)), choice], 1e-9, 1))
                    conf = lp + temperature * (1 - (it + 1) / n_iter) * rng.gumbel(size=len(choice))
                else:
                    choice, conf = joint.argmax(1), joint.max(1)
            remain_after = int(np.floor(total * np.cos(np.pi / 2 * (it + 1) / n_iter)))
            n_commit = len(todo) - remain_after if it < n_iter - 1 else len(todo)
            order = todo[np.argsort(-conf[todo], kind="stable")]
            commit = order[:n_commit]
            known[commit] = choice[commit]
            gi = s0 + commit
            p_ev[gi], p_ty[gi] = pe[commit], pt[commit]
            todo = order[n_commit:]
        dec[s0:keep_to] = known[: keep_to - s0]
        s0 = keep_to
    return dec, p_ev, p_ty


def _f1(tp_p: float, n_pred: float, tp_r: float, n_gt: float) -> float:
    if n_pred == 0 or n_gt == 0 or tp_p == 0:
        return 0.0
    p, r = tp_p / n_pred, tp_r / n_gt
    return 2 * p * r / (p + r)


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for d in range(1, r + 1):
        out[d:] |= m[:-d]
        out[:-d] |= m[d:]
    return out


def topk_mask(score: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    s = np.where(valid, score, -np.inf)
    out = np.zeros(len(s), dtype=bool)
    if k > 0:
        out[np.argsort(-s, kind="stable")[:k]] = True
    return out & valid


def song_metrics(labels: np.ndarray, p_ev: np.ndarray, p_ty: np.ndarray | None) -> dict[str, float]:
    valid = labels >= 0
    lab = np.where(valid, labels, 0)
    gt = lab > 0
    k = int(gt.sum())
    pred_k = topk_mask(p_ev, valid, k)
    pred_05 = (p_ev > 0.5) & valid
    tp = pred_k & gt
    m = {
        "f1_k": _f1(tp.sum(), pred_k.sum(), tp.sum(), k),
        "f1_k_tol": _f1((pred_k & _dilate(gt, 1)).sum(), pred_k.sum(), (gt & _dilate(pred_k, 1)).sum(), k),
        "f1_05": _f1((pred_05 & gt).sum(), pred_05.sum(), (pred_05 & gt).sum(), k),
        "dens_05": float(pred_05.sum() / max(k, 1)),
    }
    gt_cls = lab[tp]
    counts = np.bincount(lab[gt], minlength=10)
    m["type_major"] = float(counts.max() / max(k, 1))
    gt_hits = _HIT[lab] & gt
    ka_gt = float(_KA[lab][gt_hits].mean()) if gt_hits.any() else float("nan")
    m["ka_gt"] = ka_gt
    m["color_major"] = max(ka_gt, 1 - ka_gt) if gt_hits.any() else float("nan")
    if p_ty is None:
        m |= {"type_acc": float("nan"), "color_acc": float("nan"), "ka_pred": float("nan")}
        return m
    pred_cls = p_ty.argmax(-1) + 1
    m["type_acc"] = float((pred_cls[tp] == gt_cls).mean()) if tp.any() else float("nan")
    both_hit = tp & _HIT[lab] & _HIT[pred_cls]
    m["color_acc"] = float((_KA[pred_cls][both_hit] == _KA[lab][both_hit]).mean()) if both_hit.any() else float("nan")
    pred_hits = pred_k & _HIT[pred_cls]
    m["ka_pred"] = float(_KA[pred_cls][pred_hits].mean()) if pred_hits.any() else float("nan")
    return m


class PriorBaseline:
    """P(event | course, position in beat, beat in bar) counted on train items."""

    def __init__(self, store: SongStore, items: list[Item]) -> None:
        shape = (len(COURSES), TICKS_PER_BEAT, MAX_BEAT)
        hits, tot = np.zeros(shape), np.zeros(shape)
        for it in items:
            lab = store.arr(it, "labels")
            pos = store.arr(it, "pos")
            beat = np.minimum(store.arr(it, "beat"), MAX_BEAT - 1)
            v = lab >= 0
            np.add.at(tot[it.course], (pos[v], beat[v]), 1)
            np.add.at(hits[it.course], (pos[v], beat[v]), (lab[v] > 0).astype(float))
        self.p = hits / np.maximum(tot, 1)

    def score(self, store: SongStore, item: Item) -> np.ndarray:
        pos = store.arr(item, "pos")
        beat = np.minimum(store.arr(item, "beat"), MAX_BEAT - 1)
        rng = np.random.default_rng(0)
        return self.p[item.course, pos, beat] + 1e-6 * rng.random(len(pos))


def onset_score(store: SongStore, item: Item, radius: int = 2) -> np.ndarray:
    mel = np.asarray(store.mel(item.key), dtype=np.float32)
    o = onset_curve(mel)
    f = store.arr(item, "frames").astype(np.int64)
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


# position in beat (0..11) → group: 0 beat, 1 8th, 2 16th, 3 triplet, 4 other
_POS_GROUP = np.array([0, 4, 4, 2, 3, 4, 1, 4, 3, 2, 4, 4])


def decoded_metrics(labels: np.ndarray, dec: np.ndarray, pos: np.ndarray | None = None) -> dict[str, float]:
    """Metrics of the decoded chart itself (the model chooses how many notes): f1_dec, dens_dec,
    color_dec (DON/KA agreement on ticks that are hits in both)."""
    valid = labels >= 0
    lab = np.where(valid, labels, 0)
    gt, pr = lab > 0, (dec > 0) & valid
    tp = (gt & pr).sum()
    both = gt & pr & _HIT[lab] & _HIT[np.clip(dec, 0, 9)]
    out = {
        "f1_dec": _f1(tp, pr.sum(), tp, gt.sum()),
        "dens_dec": float(pr.sum() / max(gt.sum(), 1)),
        "color_dec": float((_KA[lab][both] == _KA[np.clip(dec, 0, 9)][both]).mean()) if both.any() else float("nan"),
    }
    if pos is not None:
        g = _POS_GROUP[pos]
        hg = np.bincount(g[gt], minlength=5) / max(gt.sum(), 1)
        hp = np.bincount(g[pr], minlength=5) / max(pr.sum(), 1)
        out["pos_tv"] = float(0.5 * np.abs(hg - hp).sum())  # 0 = same on/off-beat mix as GT
        n = len(lab) // 48 * 48
        g4, p4 = gt[:n].reshape(-1, 48).sum(1), pr[:n].reshape(-1, 48).sum(1)
        out["dens_corr"] = float(np.corrcoef(g4, p4)[0, 1]) if n >= 48 * 8 and g4.std() > 0 and p4.std() > 0 else float("nan")
    return out


def evaluate(model, store: SongStore, items: list[Item], device: torch.device, prior: PriorBaseline | None = None, window: int = 768) -> dict:
    """Returns {"model": {...}, "onset": {...}, "prior": {...}} keyed by course + "all"."""
    was_training = model.training
    model.eval()
    res: dict[str, list] = {"model": [], "onset": [], "prior": []}
    for it in items:
        labels = store.arr(it, "labels")
        if getattr(model.cfg, "masked", False):
            dec, p_ev, p_ty = decode_song(model, store, it, device, window=window, stride=window // 2)
            res["model"].append((it.course, song_metrics(labels, p_ev, p_ty) | decoded_metrics(labels, dec, store.arr(it, "pos").astype(np.int64))))
        else:
            p_ev, p_ty = predict_song(model, store, it, device, window=window, stride=window // 2)
            res["model"].append((it.course, song_metrics(labels, p_ev, p_ty)))
        res["onset"].append((it.course, song_metrics(labels, onset_score(store, it), None)))
        if prior is not None:
            res["prior"].append((it.course, song_metrics(labels, prior.score(store, it), None)))
    model.train(was_training)
    return {k: _aggregate(v) for k, v in res.items() if v}
