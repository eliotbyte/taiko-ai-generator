"""Roll/balloon share — sanity check for chart generation quality."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from chart_parser import NoteType, parse_file
from train.constants import NOTE_CLASSES, NOTE_TO_IDX
from train.grid import GridSlot

ROLL_IDX = frozenset(
    {
        NOTE_TO_IDX["ROLL_START"],
        NOTE_TO_IDX["ROLL_BIG_START"],
        NOTE_TO_IDX["ROLL_END"],
    }
)
BALLOON_IDX = frozenset(
    {
        NOTE_TO_IDX["BALLOON_START"],
        NOTE_TO_IDX["BALLOON_BIG_START"],
    }
)
ROLL_START_IDX = frozenset(
    {
        NOTE_TO_IDX["ROLL_START"],
        NOTE_TO_IDX["ROLL_BIG_START"],
    }
)
SKIP_IDX = frozenset({NOTE_TO_IDX["REST"], NOTE_TO_IDX["HIDDEN"]})

ROLL_TYPES = frozenset(
    {
        NoteType.ROLL_START,
        NoteType.ROLL_BIG_START,
        NoteType.ROLL_END,
    }
)
BALLOON_TYPES = frozenset(
    {
        NoteType.BALLOON_START,
        NoteType.BALLOON_BIG_START,
    }
)
ROLL_START_TYPES = frozenset(
    {
        NoteType.ROLL_START,
        NoteType.ROLL_BIG_START,
    }
)


@dataclass(frozen=True)
class CompositionStats:
    n_notes: int
    roll_pct: float
    balloon_pct: float
    roll_start_pct: float
    sustained_pct: float  # roll + balloon

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def composition_from_slots(slots: list[GridSlot]) -> CompositionStats:
    active = [s for s in slots if s.note_idx not in SKIP_IDX]
    n = len(active)
    if n == 0:
        return CompositionStats(0, 0.0, 0.0, 0.0, 0.0)
    n_roll = sum(1 for s in active if s.note_idx in ROLL_IDX)
    n_balloon = sum(1 for s in active if s.note_idx in BALLOON_IDX)
    n_roll_start = sum(1 for s in active if s.note_idx in ROLL_START_IDX)
    return CompositionStats(
        n_notes=n,
        roll_pct=100.0 * n_roll / n,
        balloon_pct=100.0 * n_balloon / n,
        roll_start_pct=100.0 * n_roll_start / n,
        sustained_pct=100.0 * (n_roll + n_balloon) / n,
    )


def composition_from_tja(
    path: Path | str,
    course: str = "Normal",
) -> CompositionStats:
    result = parse_file(path)
    if result.song is None:
        return CompositionStats(0, 0.0, 0.0, 0.0, 0.0)
    for c in result.song.courses:
        if c.name == course:
            events = [e for e in c.events if e.note_type != NoteType.REST]
            n = len(events)
            if n == 0:
                return CompositionStats(0, 0.0, 0.0, 0.0, 0.0)
            n_roll = sum(1 for e in events if e.note_type in ROLL_TYPES)
            n_balloon = sum(1 for e in events if e.note_type in BALLOON_TYPES)
            n_roll_start = sum(1 for e in events if e.note_type in ROLL_START_TYPES)
            return CompositionStats(
                n_notes=n,
                roll_pct=100.0 * n_roll / n,
                balloon_pct=100.0 * n_balloon / n,
                roll_start_pct=100.0 * n_roll_start / n,
                sustained_pct=100.0 * (n_roll + n_balloon) / n,
            )
    return CompositionStats(0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class CompositionCompare:
    course: str
    gt: CompositionStats
    pred_raw: CompositionStats
    pred_exported: CompositionStats | None
    roll_delta_pp: float
    balloon_delta_pp: float
    sustained_delta_pp: float
    roll_ratio: float | None
    balloon_ratio: float | None
    generation_ok: bool
    flags: tuple[str, ...]

    def to_dict(self) -> dict:
        out: dict = {
            "course": self.course,
            "gt": self.gt.to_dict(),
            "pred_raw": self.pred_raw.to_dict(),
            "roll_delta_pp": round(self.roll_delta_pp, 2),
            "balloon_delta_pp": round(self.balloon_delta_pp, 2),
            "sustained_delta_pp": round(self.sustained_delta_pp, 2),
            "generation_ok": self.generation_ok,
            "flags": list(self.flags),
        }
        if self.roll_ratio is not None:
            out["roll_ratio"] = round(self.roll_ratio, 2)
        if self.balloon_ratio is not None:
            out["balloon_ratio"] = round(self.balloon_ratio, 2)
        if self.pred_exported is not None:
            out["pred_exported"] = self.pred_exported.to_dict()
        return out


def _ratio(pred_pct: float, gt_pct: float) -> float | None:
    if gt_pct < 0.5:
        return None if pred_pct < 0.5 else float("inf")
    return pred_pct / gt_pct


def compare_composition(
    gt: CompositionStats,
    pred_raw: CompositionStats,
    *,
    course: str = "Normal",
    pred_exported: CompositionStats | None = None,
) -> CompositionCompare:
    flags: list[str] = []
    roll_delta = pred_raw.roll_pct - gt.roll_pct
    balloon_delta = pred_raw.balloon_pct - gt.balloon_pct
    sustained_delta = pred_raw.sustained_pct - gt.sustained_pct
    roll_ratio = _ratio(pred_raw.roll_pct, gt.roll_pct)
    balloon_ratio = _ratio(pred_raw.balloon_pct, gt.balloon_pct)

    if pred_raw.sustained_pct >= 50.0:
        flags.append("sustained_spam>=50%")
    if roll_delta >= 20.0:
        flags.append(f"roll+{roll_delta:.0f}pp")
    if balloon_delta >= 15.0:
        flags.append(f"balloon+{balloon_delta:.0f}pp")
    if roll_ratio is not None and roll_ratio >= 5.0:
        flags.append(f"roll_x{roll_ratio:.1f}")
    elif roll_ratio == float("inf"):
        flags.append("roll_gt~0_pred_high")
    if balloon_ratio is not None and balloon_ratio >= 5.0:
        flags.append(f"balloon_x{balloon_ratio:.1f}")
    elif balloon_ratio == float("inf"):
        flags.append("balloon_gt~0_pred_high")
    if pred_raw.n_notes == 0:
        flags.append("pred_empty")

    generation_ok = len(flags) == 0
    return CompositionCompare(
        course=course,
        gt=gt,
        pred_raw=pred_raw,
        pred_exported=pred_exported,
        roll_delta_pp=roll_delta,
        balloon_delta_pp=balloon_delta,
        sustained_delta_pp=sustained_delta,
        roll_ratio=roll_ratio if roll_ratio != float("inf") else None,
        balloon_ratio=balloon_ratio if balloon_ratio != float("inf") else None,
        generation_ok=generation_ok,
        flags=tuple(flags),
    )


def format_compare_line(cmp: CompositionCompare) -> str:
    ok = "OK" if cmp.generation_ok else "BAD"
    flags = ",".join(cmp.flags) if cmp.flags else "-"
    return (
        f"[{ok}] {cmp.course}: "
        f"roll {cmp.gt.roll_pct:.1f}%→{cmp.pred_raw.roll_pct:.1f}% "
        f"balloon {cmp.gt.balloon_pct:.1f}%→{cmp.pred_raw.balloon_pct:.1f}% "
        f"sustained {cmp.gt.sustained_pct:.1f}%→{cmp.pred_raw.sustained_pct:.1f}% "
        f"({flags})"
    )
