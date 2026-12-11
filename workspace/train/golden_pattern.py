"""Pattern stats on predicted grid slots (collapse / metronome detection)."""

from __future__ import annotations

from collections import Counter

from train.constants import NOTE_TO_IDX
from train.grid import GridSlot

_DON = NOTE_TO_IDX["DON"]
_KA = NOTE_TO_IDX["KA"]


def slot_pattern_metrics(slots: list[GridSlot], *, bar_len: int = 16) -> dict:
    """Per-song DON/KA ratio and bar-pattern diversity."""
    don = ka = 0
    bars: list[str] = []
    for i in range(0, len(slots), bar_len):
        chunk = slots[i : i + bar_len]
        sig = "".join(
            "1" if s.note_idx == _DON else "2" if s.note_idx == _KA else "0"
            for s in chunk
        )
        if any(c != "0" for c in sig):
            bars.append(sig)
        for s in chunk:
            if s.note_idx == _DON:
                don += 1
            elif s.note_idx == _KA:
                ka += 1

    c = Counter(bars)
    top_sig, top_n = c.most_common(1)[0] if c else ("", 0)
    n_notes = don + ka
    return {
        "don": don,
        "ka": ka,
        "ka_ratio": ka / max(n_notes, 1),
        "unique_bars": len(c),
        "n_bars": len(bars),
        "top_bar": top_sig,
        "top_bar_pct": top_n / max(len(bars), 1),
    }


def aggregate_pattern_metrics(per_song: dict[str, dict]) -> dict:
    """Sum/average pattern stats across golden songs."""
    if not per_song:
        return {
            "don": 0,
            "ka": 0,
            "ka_ratio": 0.0,
            "unique_bars": 0,
            "n_bars": 0,
            "top_bar": "",
            "top_bar_pct": 0.0,
        }

    don = sum(r.get("don", 0) for r in per_song.values())
    ka = sum(r.get("ka", 0) for r in per_song.values())
    n_notes = don + ka
    all_bars: Counter[str] = Counter()
    unique_bars = 0
    n_bars = 0
    for r in per_song.values():
        unique_bars += int(r.get("unique_bars", 0))
        n_bars += int(r.get("n_bars", 0))
        top = r.get("top_bar", "")
        if top:
            all_bars[top] += int(r.get("n_bars", 0) * r.get("top_bar_pct", 0))

    top_sig, _ = all_bars.most_common(1)[0] if all_bars else ("", 0)
    top_pct = 0.0
    if n_bars and top_sig:
        top_pct = sum(
            r.get("n_bars", 0) * r.get("top_bar_pct", 0)
            for r in per_song.values()
            if r.get("top_bar") == top_sig
        ) / n_bars

    return {
        "don": don,
        "ka": ka,
        "ka_ratio": ka / max(n_notes, 1),
        "unique_bars": unique_bars,
        "n_bars": n_bars,
        "top_bar": top_sig,
        "top_bar_pct": top_pct,
    }
