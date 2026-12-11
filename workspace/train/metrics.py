"""Chart evaluation metrics (onset F1, etc.)."""

from __future__ import annotations

from dataclasses import dataclass

from .constants import NOTE_CLASSES, NOTE_TO_IDX

# Collapsed types for baseline-compatible onset F1
COLLAPSE_MAP = {
    "DON": "DON",
    "KA": "KA",
    "DON_BIG": "DON",
    "KA_BIG": "KA",
    "DON_2P": "DON",
    "KA_2P": "KA",
}


def collapse_type(name: str) -> str | None:
    return COLLAPSE_MAP.get(name)


@dataclass(frozen=True)
class ChartEvent:
    time: float
    type: str


def slots_to_events(
    chart_times: list[float],
    note_indices: list[int],
    *,
    collapse: bool = False,
    drop_rolls: bool = True,
) -> list[ChartEvent]:
    events: list[ChartEvent] = []
    skip = {
        NOTE_TO_IDX["REST"],
        NOTE_TO_IDX["ROLL_START"],
        NOTE_TO_IDX["ROLL_BIG_START"],
        NOTE_TO_IDX["BALLOON_START"],
        NOTE_TO_IDX["BALLOON_BIG_START"],
        NOTE_TO_IDX["ROLL_END"],
        NOTE_TO_IDX["HIDDEN"],
    }
    for t, idx in zip(chart_times, note_indices):
        if idx in skip:
            continue
        if drop_rolls and NOTE_CLASSES[idx] in (
            "ROLL_START",
            "ROLL_BIG_START",
            "BALLOON_START",
            "BALLOON_BIG_START",
            "ROLL_END",
        ):
            continue
        name = NOTE_CLASSES[idx]
        if collapse:
            name = collapse_type(name)
            if name is None:
                continue
        events.append(ChartEvent(time=float(t), type=name))
    return events


def unified_events_to_chart(
    events: list[dict], *, collapse: bool = False
) -> list[ChartEvent]:
    out: list[ChartEvent] = []
    skip_types = {
        "ROLL_START",
        "ROLL_BIG_START",
        "BALLOON_START",
        "BALLOON_BIG_START",
        "ROLL_END",
        "HIDDEN",
        "UNKNOWN",
    }
    for ev in events:
        t = ev["type"]
        if t in skip_types:
            continue
        if collapse:
            t2 = collapse_type(t)
            if t2 is None:
                continue
            t = t2
        out.append(ChartEvent(time=float(ev["time"]), type=t))
    return out


def _match_events(
    pred: list[ChartEvent],
    gt: list[ChartEvent],
    tol_sec: float,
    *,
    type_aware: bool,
) -> tuple[int, int, int]:
    if not pred and not gt:
        return 0, 0, 0
    if not pred:
        return 0, 0, len(gt)
    if not gt:
        return 0, len(pred), 0

    pred = sorted(pred, key=lambda e: e.time)
    gt = sorted(gt, key=lambda e: e.time)
    used_gt: set[int] = set()
    tp = 0
    for p in pred:
        best_j = -1
        best_d = tol_sec + 1.0
        for j, g in enumerate(gt):
            if j in used_gt:
                continue
            d = abs(p.time - g.time)
            if d <= tol_sec and d < best_d:
                if not type_aware or p.type == g.type:
                    best_d = d
                    best_j = j
        if best_j >= 0:
            tp += 1
            used_gt.add(best_j)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn


def onset_f1(
    pred: list[ChartEvent],
    gt: list[ChartEvent],
    *,
    tol_ms: float = 25.0,
    type_aware: bool = True,
) -> dict[str, float]:
    tol = tol_ms / 1000.0
    tp, fp, fn = _match_events(pred, gt, tol, type_aware=type_aware)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}
