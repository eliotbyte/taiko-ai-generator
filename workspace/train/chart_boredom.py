"""Per-chart boredom score: high = metronome / no Ka / on-beat / repetitive."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .grid import GridSlot
from .v01_labels import FULL_TO_V01, V01_TO_IDX

_V01_DON = V01_TO_IDX["DON"]
_V01_KA = V01_TO_IDX["KA"]

# gap in [0,31] × type in {0,1}
_PATTERN_VOCAB = 32 * 2
_CV_REF = 1.0

_BOREDOM_WEIGHTS = {
    "m_grid": 0.25,
    "m_ka": 0.15,
    "m_alt": 0.15,
    "m_beat": 0.20,
    "m_ent": 0.15,
    "m_ioi": 0.10,
}


@dataclass(frozen=True)
class BoredomFeatures:
    n_slots: int
    n_notes: int
    ka_ratio: float
    alternation: float
    syncopation: float
    pattern_entropy: float
    top_bar_pct: float
    unique_bars: int
    n_bars: int
    m_grid: float
    m_ka: float
    m_alt: float
    m_beat: float
    m_ent: float
    m_ioi: float
    raw_boredom: float
    boredom_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "n_slots": self.n_slots,
            "n_notes": self.n_notes,
            "ka_ratio": self.ka_ratio,
            "alternation": self.alternation,
            "syncopation": self.syncopation,
            "pattern_entropy": self.pattern_entropy,
            "top_bar_pct": self.top_bar_pct,
            "unique_bars": self.unique_bars,
            "n_bars": self.n_bars,
            "m_grid": self.m_grid,
            "m_ka": self.m_ka,
            "m_alt": self.m_alt,
            "m_beat": self.m_beat,
            "m_ent": self.m_ent,
            "m_ioi": self.m_ioi,
            "raw_boredom": self.raw_boredom,
            "boredom_score": self.boredom_score,
        }


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def _entropy_from_counts(counts: dict[tuple[int, int], int]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / tot
        h -= p * math.log(p + 1e-12)
    return float(h)


def _to_v01(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.size == 0:
        return labels
    if int(labels.max()) <= 2:
        return labels
    return FULL_TO_V01[labels]


def _bar_stats(v01: np.ndarray, *, bar_len: int = 16) -> tuple[float, int, int]:
    bars: list[str] = []
    for i in range(0, len(v01), bar_len):
        chunk = v01[i : i + bar_len]
        sig = "".join("1" if x == _V01_DON else "2" if x == _V01_KA else "0" for x in chunk)
        if any(c != "0" for c in sig):
            bars.append(sig)
    if not bars:
        return 0.0, 0, 0
    c = Counter(bars)
    _, top_n = c.most_common(1)[0]
    return top_n / len(bars), len(c), len(bars)


def _ioi_boredom(note_pos: np.ndarray) -> float:
    if note_pos.size < 2:
        return 1.0 if note_pos.size == 1 else 0.0
    ioi = np.diff(note_pos.astype(np.float64))
    mean = float(ioi.mean())
    if mean <= 1e-9:
        return 1.0
    cv = float(ioi.std()) / mean
    return _clamp01(1.0 - cv / _CV_REF)


def slot_boredom_features(
    labels: np.ndarray,
    *,
    bar_len: int = 16,
    norm_low: float | None = None,
    norm_high: float | None = None,
) -> BoredomFeatures:
    """Compute boredom from per-slot labels (full note idx or v01 0/1/2)."""
    v01 = _to_v01(labels)
    n_slots = int(v01.shape[0])
    is_don = v01 == _V01_DON
    is_ka = v01 == _V01_KA
    is_note = is_don | is_ka
    n_notes = int(is_note.sum())

    ka_ratio = float(is_ka.sum()) / max(n_notes, 1)
    top_bar_pct, unique_bars, n_bars = _bar_stats(v01, bar_len=bar_len)

    if n_notes >= 2:
        note_pos = np.nonzero(is_note)[0].astype(np.int64)
        note_type = np.where(is_don[note_pos], 0, 1).astype(np.int8)
        alternation = float((note_type[1:] != note_type[:-1]).mean())
    else:
        note_pos = np.nonzero(is_note)[0].astype(np.int64)
        alternation = 0.0

    if n_notes > 0:
        strong = (note_pos % 4) == 0
        syncopation = float((~strong).mean())
    else:
        syncopation = 0.0

    counts: dict[tuple[int, int], int] = {}
    if n_notes >= 2:
        note_type = np.where(is_don[note_pos], 0, 1).astype(np.int8)
        gaps = np.clip(np.diff(note_pos) - 1, 0, 31).astype(np.int64)
        for g, t in zip(gaps.tolist(), note_type[1:].tolist()):
            counts[(int(g), int(t))] = counts.get((int(g), int(t)), 0) + 1
    pattern_entropy = _entropy_from_counts(counts)

    m_grid = _clamp01(top_bar_pct)
    m_ka = _clamp01(1.0 - ka_ratio)
    m_alt = _clamp01(1.0 - alternation)
    m_beat = _clamp01(1.0 - syncopation)
    m_ent = _clamp01(1.0 - pattern_entropy / math.log(_PATTERN_VOCAB))
    m_ioi = _ioi_boredom(note_pos)

    raw = (
        _BOREDOM_WEIGHTS["m_grid"] * m_grid
        + _BOREDOM_WEIGHTS["m_ka"] * m_ka
        + _BOREDOM_WEIGHTS["m_alt"] * m_alt
        + _BOREDOM_WEIGHTS["m_beat"] * m_beat
        + _BOREDOM_WEIGHTS["m_ent"] * m_ent
        + _BOREDOM_WEIGHTS["m_ioi"] * m_ioi
    )

    score = raw
    if norm_low is not None and norm_high is not None:
        score = normalize_boredom(raw, low_raw=norm_low, high_raw=norm_high)

    return BoredomFeatures(
        n_slots=n_slots,
        n_notes=n_notes,
        ka_ratio=ka_ratio,
        alternation=alternation,
        syncopation=syncopation,
        pattern_entropy=pattern_entropy,
        top_bar_pct=top_bar_pct,
        unique_bars=unique_bars,
        n_bars=n_bars,
        m_grid=m_grid,
        m_ka=m_ka,
        m_alt=m_alt,
        m_beat=m_beat,
        m_ent=m_ent,
        m_ioi=m_ioi,
        raw_boredom=raw,
        boredom_score=score,
    )


def boredom_from_slots(
    slots: list[GridSlot],
    *,
    bar_len: int = 16,
    norm_low: float | None = None,
    norm_high: float | None = None,
) -> dict:
    """Wrapper for inference eval: GridSlot list → boredom dict."""
    labels = np.array([s.note_idx for s in slots], dtype=np.int64)
    return slot_boredom_features(
        labels,
        bar_len=bar_len,
        norm_low=norm_low,
        norm_high=norm_high,
    ).to_dict()


def _make_v01_pattern(n: int, fn) -> np.ndarray:
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        out[i] = fn(i)
    return out


def synthetic_anchor_labels() -> dict[str, np.ndarray]:
    """Synthetic slot patterns for anchor calibration."""
    n = 256

    def don_every_slot(i: int) -> int:
        return _V01_DON

    def don_every_beat(i: int) -> int:
        return _V01_DON if i % 4 == 0 else 0

    def don_ka_alternate(i: int) -> int:
        return _V01_DON if i % 2 == 0 else _V01_KA

    sync_positions = frozenset({1, 3, 6, 10, 13, 17, 20, 24, 27, 30})

    def syncopated_mix(i: int) -> int:
        if (i % 32) not in sync_positions:
            return 0
        return _V01_KA if i % 2 else _V01_DON

    return {
        "don_every_slot": _make_v01_pattern(n, don_every_slot),
        "don_every_beat": _make_v01_pattern(n, don_every_beat),
        "don_ka_alternate": _make_v01_pattern(n, don_ka_alternate),
        "syncopated_mix": _make_v01_pattern(n, syncopated_mix),
    }


def synthetic_anchor_features() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name, labels in synthetic_anchor_labels().items():
        feat = slot_boredom_features(labels)
        out[name] = feat.to_dict()
    return out


def resolve_normalization_bounds(
    *,
    corpus_raws: list[float] | None = None,
    json_path: Path | None = None,
) -> dict[str, float | dict]:
    """Anchor high + corpus p05 low so GT median lands ~0.25–0.40."""
    from pathlib import Path as _Path

    if json_path is None:
        json_path = _Path(__file__).resolve().parents[1] / "data" / "scores" / "boredom_normal.json"
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            norm = data.get("normalization") or {}
            low = norm.get("low_raw")
            high = norm.get("high_raw")
            if low is not None and high is not None:
                return {
                    "low_raw": float(low),
                    "high_raw": float(high),
                    "anchors": norm.get("anchors") or synthetic_anchor_features(),
                    "source": "boredom_normal.json",
                }
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    anchors = synthetic_anchor_features()
    high_raw = float(anchors["don_every_slot"]["raw_boredom"])
    if corpus_raws:
        low_raw = float(np.percentile(np.asarray(corpus_raws, dtype=np.float64), 5))
    else:
        low_raw = float(anchors["syncopated_mix"]["raw_boredom"])
    return {
        "low_raw": low_raw,
        "high_raw": high_raw,
        "anchors": anchors,
        "source": "corpus_p05" if corpus_raws else "syncopated_mix",
    }


def default_normalization_anchors() -> dict[str, float | dict]:
    """Low/high raw boredom for anchor-normalized score in [0,1]."""
    bounds = resolve_normalization_bounds()
    return {
        "low_raw": float(bounds["low_raw"]),
        "high_raw": float(bounds["high_raw"]),
        "anchors": bounds["anchors"],
    }


def normalize_boredom(raw: float, *, low_raw: float, high_raw: float) -> float:
    denom = high_raw - low_raw
    if denom <= 1e-9:
        return 0.5
    return _clamp01((float(raw) - low_raw) / denom)


def aggregate_boredom(per_song: dict[str, dict]) -> dict:
    """Mean boredom across songs (for golden eval aggregate)."""
    if not per_song:
        return {"boredom_score": 0.0, "raw_boredom": 0.0, "ka_ratio": 0.0, "n_songs": 0}
    scores = [float(r.get("boredom_score", 0.0)) for r in per_song.values()]
    raws = [float(r.get("raw_boredom", 0.0)) for r in per_song.values()]
    kas = [float(r.get("ka_ratio", 0.0)) for r in per_song.values()]
    n = len(scores)
    return {
        "boredom_score": sum(scores) / n,
        "raw_boredom": sum(raws) / n,
        "ka_ratio": sum(kas) / n,
        "n_songs": n,
    }


def boredom_gate(boredom_score: float) -> float:
    """Deploy multiplier: penalize metronome charts."""
    b = float(boredom_score)
    if b > 0.85:
        return 0.4
    if b > 0.75:
        return 0.5
    if b > 0.65:
        return 0.75
    if b > 0.55:
        return 0.9
    return 1.0
