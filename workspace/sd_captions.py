"""Build Stable Diffusion LoRA captions (booru-style comma-separated tags).

SD1.5 / anime LoRA convention (kohya / A1111):
  - one line per image, matching basename .txt
  - trigger word(s) first
  - comma-separated tags, lowercase preferred
  - ONLY track-derivable signals (bpm, genres, bpm-change) — no pack/folder tags

Example:
  taiko chart, bpm 182, punk, rock, metal, bpm change, 4 difficulties
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

_WS = Path(__file__).resolve().parent
DEFAULT_GENRE_CHUNKS = _WS / "data" / "genre_chunks.jsonl"
DEFAULT_CHART_STYLE = _WS / "data" / "chart_style.jsonl"

# Fixed trigger — keep identical across the dataset
TRIGGER = "taiko chart"


def _slug_tag(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def load_jsonl_index(path: Path, *, key: str = "id") -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kid = rec.get(key)
            if isinstance(kid, str):
                out[kid] = rec
    return out


def aggregate_musicnn_tags(
    genre_rec: dict | None,
    *,
    top_k: int = 5,
    min_mean: float = 0.04,
) -> list[tuple[str, float]]:
    """Mean-pool chunk top3 scores → ranked (label, mean_score)."""
    if not genre_rec:
        return []
    chunks = genre_rec.get("chunks") or []
    if not chunks:
        return []
    acc: dict[str, float] = defaultdict(float)
    for ch in chunks:
        for t in ch.get("top3") or []:
            label = t.get("label")
            if not label:
                continue
            acc[str(label)] += float(t.get("score") or 0.0)
    n = float(len(chunks))
    ranked = sorted(
        ((lab, sc / n) for lab, sc in acc.items()),
        key=lambda x: -x[1],
    )
    return [(lab, sc) for lab, sc in ranked if sc >= min_mean][:top_k]


def build_sd_caption(
    *,
    song_id: str,
    bpm: float | None,
    has_bpmchange: bool | None = None,
    dominant_genre: str | None = None,
    musicnn_top: list[tuple[str, float]] | None = None,
    n_difficulties: int = 4,
    extra_tags: list[str] | None = None,
) -> dict:
    """Return {caption, tags, ...} for training .txt + UI preview.

    Pack/folder tags are intentionally omitted — inference only has audio+bpm+genres.
    """
    del song_id  # kept for call-site symmetry; not used in tags
    tags: list[str] = [TRIGGER]

    if bpm is not None and bpm > 0:
        tags.append(f"bpm {int(round(float(bpm)))}")

    seen = {TRIGGER}
    genre_tags: list[str] = []

    if dominant_genre:
        g = _slug_tag(dominant_genre)
        if g and g not in seen:
            genre_tags.append(g)
            seen.add(g)

    for lab, _sc in musicnn_top or []:
        g = _slug_tag(lab)
        if g and g not in seen:
            genre_tags.append(g)
            seen.add(g)

    tags.extend(genre_tags)

    if has_bpmchange:
        tags.append("bpm change")

    if n_difficulties > 0:
        tags.append(f"{int(n_difficulties)} difficulties")

    for t in extra_tags or []:
        g = _slug_tag(t)
        if g and g not in seen:
            tags.append(g)
            seen.add(g)

    caption = ", ".join(tags)
    return {
        "caption": caption,
        "tags": tags,
        "trigger": TRIGGER,
        "genre_tags": genre_tags,
        "bpm": int(round(float(bpm))) if bpm and bpm > 0 else None,
        "format": "booru_comma_sd15",
    }


def span_tag(t0: float, t1: float) -> str:
    """Where this crop sits on the full track, e.g. 'track 12%-35%'."""
    a = max(0.0, min(1.0, float(t0)))
    b = max(0.0, min(1.0, float(t1)))
    if b < a:
        a, b = b, a
    return f"track {int(round(a * 100))}%-{int(round(b * 100))}%"


def strip_position_tags(caption: str) -> str:
    """Remove legacy span / track position tags from a caption line."""
    parts = [p.strip() for p in caption.split(",") if p.strip()]
    kept: list[str] = []
    for p in parts:
        pl = p.lower()
        if pl.startswith("span ") or pl.startswith("track "):
            continue
        kept.append(p)
    return ", ".join(kept)


def caption_for_song(
    song_id: str,
    *,
    bpm: float | None = None,
    genre_index: dict[str, dict] | None = None,
    style_index: dict[str, dict] | None = None,
    top_k: int = 5,
    n_difficulties: int = 4,
    span: tuple[float, float] | None = None,
) -> dict:
    style = (style_index or {}).get(song_id) or {}
    genre = (genre_index or {}).get(song_id)
    bpm_v = bpm if bpm is not None else style.get("bpm")
    has_change = style.get("has_bpmchange")
    if has_change is None and genre is not None:
        has_change = genre.get("has_bpmchange")
    dominant = style.get("dominant_genre")
    musicnn = aggregate_musicnn_tags(genre, top_k=top_k)
    extra: list[str] = []
    if span is not None:
        extra.append(span_tag(span[0], span[1]))
    return build_sd_caption(
        song_id=song_id,
        bpm=float(bpm_v) if bpm_v is not None else None,
        has_bpmchange=bool(has_change) if has_change is not None else None,
        dominant_genre=str(dominant) if dominant else None,
        musicnn_top=musicnn,
        n_difficulties=n_difficulties,
        extra_tags=extra or None,
    )
