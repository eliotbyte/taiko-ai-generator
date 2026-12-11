"""Song pool helpers for M2+ training."""

from __future__ import annotations

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
UNIFIED_PATH = _ROOT / "workspace" / "data" / "unified.jsonl"
SPLIT_PATH = _ROOT / "workspace" / "data" / "split.json"
GENRE_PATH = _ROOT / "workspace" / "data" / "genre_chunks.jsonl"
SECTION_PATH = _ROOT / "workspace" / "data" / "section_chunks.jsonl"
AUDIO_ANALYSIS = _ROOT / "reports" / "audio_analysis_data.json"
HOLDOUT_PATH = _ROOT / "workspace" / "data" / "test_holdout.json"


def load_test_holdout(path: Path = HOLDOUT_PATH) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_holdout_ids(path: Path = HOLDOUT_PATH) -> set[str]:
    data = load_test_holdout(path)
    if not data:
        return set()
    return set(data.get("all_holdout_ids") or data.get("test_ids") or [])


def load_golden_ids(path: Path = HOLDOUT_PATH) -> set[str]:
    data = load_test_holdout(path)
    if not data:
        return set()
    return set(data.get("golden_ids") or [])


def load_excluded_overrun_ids() -> set[str]:
    if not AUDIO_ANALYSIS.is_file():
        return set()
    data = json.loads(AUDIO_ANALYSIS.read_text(encoding="utf-8"))
    return {s["id"] for s in data.get("chart_over_audio_samples", [])}


def load_unified_index(path: Path = UNIFIED_PATH) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


def load_split(path: Path = SPLIT_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_id_set(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.is_file():
        return ids
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(json.loads(line)["id"])
    return ids


def select_m2_songs(
    *,
    split: str = "train",
    limit: int = 50,
    require_constant_bpm: bool = True,
    require_context: bool = True,
) -> list[str]:
    """Pick songs for M2: train/val split, filters, stable ordering."""
    split_data = load_split()
    pool = split_data["train_ids"] if split == "train" else split_data["val_ids"]
    excluded = load_excluded_overrun_ids()
    holdout = load_holdout_ids()
    unified = load_unified_index()
    genre_ids = load_id_set(GENRE_PATH) if require_context else set()
    section_ids = load_id_set(SECTION_PATH) if require_context else set()

    picked: list[str] = []
    for sid in pool:
        if sid in excluded or sid in holdout:
            continue
        rec = unified.get(sid)
        if rec is None:
            continue
        if require_constant_bpm and rec.get("has_bpmchange"):
            continue
        if require_context and (sid not in genre_ids or sid not in section_ids):
            continue
        picked.append(sid)
        if len(picked) >= limit:
            break
    return picked


def select_m3_songs(
    *,
    split: str = "train",
    require_context: bool = True,
) -> list[str]:
    """Full M3 pool: all train/val songs minus holdout and overrun."""
    split_data = load_split()
    pool = split_data["train_ids"] if split == "train" else split_data["val_ids"]
    excluded = load_excluded_overrun_ids()
    holdout = load_holdout_ids()
    genre_ids = load_id_set(GENRE_PATH) if require_context else set()
    section_ids = load_id_set(SECTION_PATH) if require_context else set()

    unified = load_unified_index()
    picked: list[str] = []
    for sid in pool:
        if sid in excluded or sid in holdout:
            continue
        rec = unified.get(sid)
        if rec is None:
            continue
        if require_context and (sid not in genre_ids or sid not in section_ids):
            continue
        picked.append(sid)
    return picked
