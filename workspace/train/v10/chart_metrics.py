"""v10 chart quality score: presence + type macro-F1 + roll integrity + onset F1 + composition gate."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from train.constants import NOTE_TO_IDX
from train.grid import GridSlot
from train.metrics import onset_f1, slots_to_events
from train.v04_labels import FULL_TO_V04, N_V04_CLASSES

from inference.chart_composition import (
    compare_composition,
    composition_from_slots,
)

REST = NOTE_TO_IDX["REST"]
ROLL_START = NOTE_TO_IDX["ROLL_START"]
ROLL_BIG_START = NOTE_TO_IDX["ROLL_BIG_START"]
ROLL_END = NOTE_TO_IDX["ROLL_END"]
ROLL_STARTS = frozenset({ROLL_START, ROLL_BIG_START})

# Weights from plan (+ density vs long-gap holes)
W_PRESENCE = 0.20
W_TYPE = 0.30
W_ROLL = 0.15
W_ONSET = 0.15
W_DENSITY = 0.20

LONG_GAP_S = 0.75


def _binary_f1(pred_pos: np.ndarray, gt_pos: np.ndarray) -> float:
    tp = int(np.logical_and(pred_pos, gt_pos).sum())
    fp = int(np.logical_and(pred_pos, ~gt_pos).sum())
    fn = int(np.logical_and(~pred_pos, gt_pos).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    if prec + rec == 0.0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


def presence_f1(pred: np.ndarray, gt: np.ndarray) -> float:
    """HIT vs REST binary F1 (GenéLive-style presence)."""
    pred = np.asarray(pred, dtype=np.int64).reshape(-1)
    gt = np.asarray(gt, dtype=np.int64).reshape(-1)
    n = min(len(pred), len(gt))
    if n == 0:
        return 0.0
    pred = pred[:n]
    gt = gt[:n]
    return _binary_f1(pred != REST, gt != REST)


def type_macro_f1(pred: np.ndarray, gt: np.ndarray) -> float:
    """Macro-F1 over V04 non-REST classes present in GT (or pred)."""
    pred = np.asarray(pred, dtype=np.int64).reshape(-1)
    gt = np.asarray(gt, dtype=np.int64).reshape(-1)
    n = min(len(pred), len(gt))
    if n == 0:
        return 0.0
    pred_v = FULL_TO_V04[pred[:n]]
    gt_v = FULL_TO_V04[gt[:n]]
    f1s: list[float] = []
    for c in range(1, N_V04_CLASSES):  # skip REST=0
        gt_c = int((gt_v == c).sum())
        pred_c = int((pred_v == c).sum())
        if gt_c == 0 and pred_c == 0:
            continue  # absent class — skip
        tp = int(((pred_v == c) & (gt_v == c)).sum())
        fp = int(((pred_v == c) & (gt_v != c)).sum())
        fn = int(((pred_v != c) & (gt_v == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def roll_integrity(pred: Sequence[int] | np.ndarray) -> float:
    """Valid roll spans / (spans + orphan_ends).

    Grid encoding: sustain = repeated ROLL_START (or ROLL_BIG_START), then ROLL_END.
    One contiguous run of the same start class counts as one span.
    Empty (no rolls) → 1.0.
    """
    seq = np.asarray(pred, dtype=np.int64).reshape(-1)
    spans = 0
    matched = 0
    orphan_ends = 0
    i = 0
    n = len(seq)
    while i < n:
        lab = int(seq[i])
        if lab in ROLL_STARTS:
            spans += 1
            kind = lab
            j = i + 1
            while j < n and int(seq[j]) == kind:
                j += 1
            # optional REST fill between sustain and END (P1 encoding)
            while j < n and int(seq[j]) == REST:
                j += 1
            if j < n and int(seq[j]) == ROLL_END:
                matched += 1
                i = j + 1
            else:
                i = j
        elif lab == ROLL_END:
            orphan_ends += 1
            i += 1
        else:
            i += 1

    denom = spans + orphan_ends
    if denom == 0:
        return 1.0
    return float(matched / denom)


def _count_roll_spans(seq: np.ndarray) -> int:
    spans = 0
    i = 0
    n = len(seq)
    while i < n:
        lab = int(seq[i])
        if lab in ROLL_STARTS:
            spans += 1
            kind = lab
            j = i + 1
            while j < n and int(seq[j]) == kind:
                j += 1
            while j < n and int(seq[j]) == REST:
                j += 1
            if j < n and int(seq[j]) == ROLL_END:
                i = j + 1
            else:
                i = j
        else:
            i += 1
    return spans


def roll_score(pred: Sequence[int] | np.ndarray, gt: Sequence[int] | np.ndarray) -> float:
    """Grammar integrity on pred, gated by recall of GT roll spans.

    Empty GT and empty pred → 1.0.
    GT has rolls but pred has none → 0.0 (v01 models must not get free R=1).
    """
    pred_a = np.asarray(pred, dtype=np.int64).reshape(-1)
    gt_a = np.asarray(gt, dtype=np.int64).reshape(-1)
    n = min(len(pred_a), len(gt_a))
    pred_a = pred_a[:n]
    gt_a = gt_a[:n]
    if np.array_equal(pred_a, gt_a):
        return 1.0
    gt_spans = _count_roll_spans(gt_a)
    pred_spans = _count_roll_spans(pred_a)
    if gt_spans == 0 and pred_spans == 0:
        return 1.0
    integrity = roll_integrity(pred_a)
    if gt_spans == 0:
        return integrity
    recall = min(1.0, pred_spans / gt_spans)
    return float(integrity * recall)


def _slots_from_indices(
    times: Sequence[float], indices: Sequence[int]
) -> list[GridSlot]:
    out: list[GridSlot] = []
    for t, idx in zip(times, indices):
        out.append(
            GridSlot(
                chart_time=float(t),
                padded_time=float(t),
                note_idx=int(idx),
                gogo=0,
                scroll_bucket=0,
            )
        )
    return out


def composition_gate(
    pred: Sequence[int] | np.ndarray,
    gt: Sequence[int] | np.ndarray,
    *,
    times: Sequence[float] | None = None,
    difficulty: str = "Normal",
) -> tuple[float, dict]:
    """1.0 if generation_ok and pred has notes; else 0.0."""
    pred_a = np.asarray(pred, dtype=np.int64).reshape(-1)
    gt_a = np.asarray(gt, dtype=np.int64).reshape(-1)
    n = min(len(pred_a), len(gt_a))
    pred_a = pred_a[:n]
    gt_a = gt_a[:n]
    if times is None:
        times_list = [float(i) * 0.1 for i in range(n)]
    else:
        times_list = [float(t) for t in list(times)[:n]]
    pred_slots = _slots_from_indices(times_list, pred_a.tolist())
    gt_slots = _slots_from_indices(times_list, gt_a.tolist())
    pred_comp = composition_from_slots(pred_slots)
    gt_comp = composition_from_slots(gt_slots)
    cmp = compare_composition(gt_comp, pred_comp, course=difficulty)
    flags = list(cmp.flags)
    # Absolute sustained>=50% is a spam detector; if GT is also dense in
    # sustain, don't zero the gate when pred tracks GT (delta < 25pp).
    if (
        "sustained_spam>=50%" in flags
        and gt_comp.sustained_pct >= 40.0
        and abs(cmp.sustained_delta_pp) < 25.0
    ):
        flags = [f for f in flags if f != "sustained_spam>=50%"]
    ok = len(flags) == 0
    gate = 0.0 if (not ok or pred_comp.n_notes == 0) else 1.0
    return gate, {
        "generation_ok": ok,
        "flags": flags,
        "pred_n_notes": pred_comp.n_notes,
        "gt_n_notes": gt_comp.n_notes,
        "sustained_pred": pred_comp.sustained_pct,
        "sustained_gt": gt_comp.sustained_pct,
    }


def long_gap_fraction(
    labels: np.ndarray,
    times: Sequence[float],
    *,
    gap_s: float = LONG_GAP_S,
) -> float:
    """Fraction of song duration spent in REST runs longer than gap_s."""
    lab = np.asarray(labels, dtype=np.int64).reshape(-1)
    t = np.asarray(list(times)[: len(lab)], dtype=np.float64)
    n = len(lab)
    if n == 0:
        return 0.0
    dt = float(np.median(np.diff(t))) if n > 1 else 0.1
    total = float(t[-1] - t[0]) + dt
    if total <= 0:
        return 0.0
    long_dur = 0.0
    i = 0
    while i < n:
        if int(lab[i]) != REST:
            i += 1
            continue
        j = i + 1
        while j < n and int(lab[j]) == REST:
            j += 1
        dur = float(t[j - 1] - t[i]) + dt
        if dur >= gap_s:
            long_dur += dur
        i = j
    return float(long_dur / total)


def density_score(
    pred: np.ndarray,
    gt: np.ndarray,
    times: Sequence[float],
    *,
    gap_s: float = LONG_GAP_S,
) -> float:
    """1.0 when hit-rate + long-gap mass match GT; punish sparse holes hard."""
    pred_a = np.asarray(pred, dtype=np.int64).reshape(-1)
    gt_a = np.asarray(gt, dtype=np.int64).reshape(-1)
    n = min(len(pred_a), len(gt_a), len(times))
    if n == 0:
        return 0.0
    pred_a = pred_a[:n]
    gt_a = gt_a[:n]
    times_n = list(times)[:n]
    gt_hit = float((gt_a != REST).mean())
    pred_hit = float((pred_a != REST).mean())
    # under-density hurts more than mild over-density
    if gt_hit < 1e-6:
        hit_term = 1.0 if pred_hit < 0.05 else max(0.0, 1.0 - pred_hit)
    else:
        under = max(0.0, gt_hit - pred_hit) / gt_hit
        over = max(0.0, pred_hit - gt_hit) / gt_hit
        hit_term = max(0.0, 1.0 - (1.5 * under + 0.5 * over))
    gt_gap = long_gap_fraction(gt_a, times_n, gap_s=gap_s)
    pred_gap = long_gap_fraction(pred_a, times_n, gap_s=gap_s)
    excess_gap = max(0.0, pred_gap - gt_gap)
    gap_term = float(np.exp(-6.0 * excess_gap))
    return float(0.45 * hit_term + 0.55 * gap_term)


def onset_f1_from_slots(
    times: Sequence[float],
    pred: Sequence[int],
    gt: Sequence[int],
    *,
    collapse: bool = False,
    tol_ms: float = 25.0,
) -> float:
    n = min(len(times), len(pred), len(gt))
    t = list(times)[:n]
    p = list(pred)[:n]
    g = list(gt)[:n]
    pred_ev = slots_to_events(t, p, collapse=collapse, drop_rolls=True)
    gt_ev = slots_to_events(t, g, collapse=collapse, drop_rolls=True)
    return float(onset_f1(pred_ev, gt_ev, tol_ms=tol_ms, type_aware=True)["f1"])


def chart_score(
    times: Sequence[float],
    pred: Sequence[int] | np.ndarray,
    gt: Sequence[int] | np.ndarray,
    *,
    difficulty: str = "Normal",
    collapse_onset: bool = False,
) -> dict:
    """
    raw = 0.20*P + 0.30*T + 0.15*R + 0.15*O + 0.20*D
    chart_score = raw * composition_gate
    """
    pred_a = np.asarray(pred, dtype=np.int64).reshape(-1)
    gt_a = np.asarray(gt, dtype=np.int64).reshape(-1)
    n = min(len(times), len(pred_a), len(gt_a))
    times_n = list(times)[:n]
    pred_a = pred_a[:n]
    gt_a = gt_a[:n]

    p = presence_f1(pred_a, gt_a)
    t = type_macro_f1(pred_a, gt_a)
    r = roll_score(pred_a, gt_a)
    o = onset_f1_from_slots(times_n, pred_a, gt_a, collapse=collapse_onset)
    d = density_score(pred_a, gt_a, times_n)
    gate, comp = composition_gate(pred_a, gt_a, times=times_n, difficulty=difficulty)
    raw = (
        W_PRESENCE * p
        + W_TYPE * t
        + W_ROLL * r
        + W_ONSET * o
        + W_DENSITY * d
    )
    score = raw * gate
    return {
        "chart_score": score,
        "raw": raw,
        "presence_f1": p,
        "type_macro_f1": t,
        "roll_integrity": r,
        "onset_f1": o,
        "density_score": d,
        "composition_gate": gate,
        "composition": comp,
        "pred_hit_rate": float((pred_a != REST).mean()),
        "gt_hit_rate": float((gt_a != REST).mean()),
        "pred_long_gap": long_gap_fraction(pred_a, times_n),
        "gt_long_gap": long_gap_fraction(gt_a, times_n),
    }


def format_chart_score(m: dict) -> str:
    return (
        f"chart={m.get('chart_score', 0):.3f} "
        f"P={m.get('presence_f1', 0):.2f} "
        f"T={m.get('type_macro_f1', 0):.2f} "
        f"R={m.get('roll_integrity', 0):.2f} "
        f"O={m.get('onset_f1', 0):.2f} "
        f"D={m.get('density_score', 0):.2f} "
        f"gate={m.get('composition_gate', 0):.0f}"
    )


def aggregate_chart_scores(per_song: dict[str, dict]) -> dict:
    if not per_song:
        return {
            "n_songs": 0,
            "chart_score": 0.0,
            "presence_f1": 0.0,
            "type_macro_f1": 0.0,
            "roll_integrity": 0.0,
            "onset_f1": 0.0,
            "density_score": 0.0,
            "composition_gate": 0.0,
            "per_song": {},
        }
    keys = (
        "chart_score",
        "presence_f1",
        "type_macro_f1",
        "roll_integrity",
        "onset_f1",
        "density_score",
        "composition_gate",
    )
    out = {k: float(np.mean([s[k] for s in per_song.values()])) for k in keys}
    out["n_songs"] = len(per_song)
    out["per_song"] = per_song
    return out
