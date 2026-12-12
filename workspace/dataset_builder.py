#!/usr/bin/env python3
"""
Build unified training-ready dataset from ESE .tja files.

Output (default under workspace/data/):
  unified.jsonl       — one JSON object per song (included only)
  split.json          — train/val song ids
  skipped.jsonl       — excluded songs with reasons
  build_stats.json    — counts summary

Schema: one JSON record per song (audio_path, offset, bpm, courses, ...)
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mutagen.oggvorbis import OggVorbis

# Allow running as script from workspace/
_ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from chart_parser import (  # noqa: E402
    NoteType,
    overlap_at_ms,
    parse_file,
    read_tja_text,
)

SCHEMA_VERSION = 1
STANDARD_DIFFICULTIES = ("Easy", "Normal", "Hard", "Oni")
EXCLUDED_PACKS = frozenset({"08 Live Festival Mode", "10 Taiko Towers", "11 Dan Dojo"})
MIN_NOTES_PER_DIFF = 1
VAL_MOD = 10  # id hash % VAL_MOD == 0 → val

# Unified event types (uppercase fixed enum)
UNIFIED_TYPES = frozenset(
    {
        "DON",
        "KA",
        "DON_BIG",
        "KA_BIG",
        "ROLL_START",
        "ROLL_BIG_START",
        "BALLOON_START",
        "ROLL_END",
        "BALLOON_BIG_START",
        "DON_2P",
        "KA_2P",
        "HIDDEN",
        "UNKNOWN",
    }
)

DATASET_ROOT = _ROOT / "dataset" / "ESE"
DEFAULT_OUT = _ROOT / "workspace" / "data"


def note_type_to_unified(nt: NoteType) -> str:
    if nt == NoteType.REST:
        raise ValueError("REST is not exported")
    return nt.value.upper()


def event_to_unified(e) -> dict[str, Any]:
    return {
        "time": round(e.time_ms / 1000.0, 4),
        "type": note_type_to_unified(e.note_type),
        "gogo": e.gogo,
        "scroll": round(e.scroll, 4),
    }


def song_id_from_path(tja_path: Path, dataset_root: Path) -> str:
    rel = tja_path.relative_to(dataset_root)
    # id = pack/song_folder (drop .tja filename for stability when one folder one song)
    parts = rel.parts
    if len(parts) >= 2:
        return "/".join(parts[:-1])
    return rel.with_suffix("").as_posix()


def resolve_audio(tja_path: Path, wave: str | None) -> Path | None:
    if not wave:
        return None
    audio = tja_path.parent / wave
    if audio.is_file():
        return audio
    for p in tja_path.parent.iterdir():
        if p.name.lower() == wave.lower():
            return p
    return None


def audio_duration_sec(audio_path: Path) -> float | None:
    try:
        return float(OggVorbis(audio_path).info.length)
    except Exception:
        return None


@dataclass
class SkipRecord:
    id: str
    tja_path: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"id": self.id, "tja_path": self.tja_path, "reason": self.reason}


@dataclass
class BuildStats:
    total_tja: int = 0
    included: int = 0
    skipped: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    train_count: int = 0
    val_count: int = 0
    total_events: dict[str, int] = field(default_factory=dict)

    def add_skip(self, reason: str) -> None:
        self.skipped += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1


def split_bucket(song_id: str) -> str:
    h = int(hashlib.sha256(song_id.encode()).hexdigest(), 16)
    return "val" if h % VAL_MOD == 0 else "train"


def build_song_record(tja_path: Path, dataset_root: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Return (record, skip_reason)."""
    rel_tja = tja_path.relative_to(dataset_root).as_posix()
    sid = song_id_from_path(tja_path, dataset_root)
    pack = tja_path.relative_to(dataset_root).parts[0]

    if pack in EXCLUDED_PACKS:
        return None, "excluded_pack"

    result = parse_file(tja_path)
    if not result.ok or not result.song:
        return None, "parse_error"

    song = result.song
    meta = song.metadata
    if meta.bpm is None:
        return None, "missing_bpm"

    audio = resolve_audio(tja_path, meta.wave)
    if audio is None:
        return None, "missing_audio"

    difficulties: dict[str, Any] = {}
    for diff in STANDARD_DIFFICULTIES:
        course = song.course(diff)
        if course is None:
            return None, "missing_difficulty"
        if course.note_count < MIN_NOTES_PER_DIFF:
            return None, "empty_difficulty"
        difficulties[diff] = {
            "level": course.level,
            "balloon": course.balloon,
            "note_count": course.note_count,
            "events": [
                event_to_unified(e)
                for e in course.events
                if e.note_type != NoteType.REST
            ],
        }

    overlap = {}
    easy, normal, hard = song.course("Easy"), song.course("Normal"), song.course("Hard")
    if easy and normal:
        overlap["easy_in_normal"] = round(overlap_at_ms(easy, normal)["rate"], 4)
    if normal and hard:
        overlap["normal_in_hard"] = round(overlap_at_ms(normal, hard)["rate"], 4)
    if hard and song.course("Oni"):
        overlap["hard_in_oni"] = round(overlap_at_ms(hard, song.course("Oni"))["rate"], 4)

    duration = audio_duration_sec(audio)
    text_upper = read_tja_text(tja_path).upper()

    record = {
        "schema_version": SCHEMA_VERSION,
        "id": sid,
        "tja_path": f"dataset/ESE/{rel_tja}",
        "audio_path": f"dataset/ESE/{audio.relative_to(dataset_root).as_posix()}",
        "pack": pack,
        "title": meta.title,
        "subtitle": meta.subtitle,
        "bpm": meta.bpm,
        "offset": round(meta.offset_sec, 4),
        "demostart": round(meta.demostart_sec, 4) if meta.demostart_sec is not None else None,
        "duration_sec": round(duration, 3) if duration else None,
        "has_bpmchange": bool(re.search(r"#BPMCHANGE", text_upper)),
        "difficulties": difficulties,
        "cascade_overlap": overlap,
        "split": split_bucket(sid),
    }
    return record, None


def build_dataset(
    dataset_root: Path | None = None,
    out_dir: Path | None = None,
    *,
    sample_path: Path | None = None,
) -> BuildStats:
    dataset_root = Path(dataset_root or DATASET_ROOT)
    out_dir = Path(out_dir or DEFAULT_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = BuildStats()
    skipped_records: list[SkipRecord] = []
    included_records: list[dict[str, Any]] = []
    train_ids: list[str] = []
    val_ids: list[str] = []

    for tja in sorted(dataset_root.rglob("*.tja")):
        if ".git" in tja.parts:
            continue
        stats.total_tja += 1
        sid = song_id_from_path(tja, dataset_root)
        record, reason = build_song_record(tja, dataset_root)
        if record is None:
            stats.add_skip(reason or "unknown")
            skipped_records.append(
                SkipRecord(
                    id=sid,
                    tja_path=f"dataset/ESE/{tja.relative_to(dataset_root).as_posix()}",
                    reason=reason or "unknown",
                )
            )
            continue

        stats.included += 1
        included_records.append(record)
        for diff in STANDARD_DIFFICULTIES:
            stats.total_events[diff] = stats.total_events.get(diff, 0) + record["difficulties"][diff][
                "note_count"
            ]

        if record["split"] == "val":
            val_ids.append(record["id"])
            stats.val_count += 1
        else:
            train_ids.append(record["id"])
            stats.train_count += 1

    # Write unified.jsonl
    unified_path = out_dir / "unified.jsonl"
    with unified_path.open("w", encoding="utf-8") as f:
        for rec in included_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # skipped.jsonl
    skipped_path = out_dir / "skipped.jsonl"
    with skipped_path.open("w", encoding="utf-8") as f:
        for sk in skipped_records:
            f.write(json.dumps(sk.to_dict(), ensure_ascii=False) + "\n")

    split_doc = {
        "schema_version": SCHEMA_VERSION,
        "strategy": f"deterministic hash(song_id) % {VAL_MOD} == 0 → val; split by song (never by event)",
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "train_ids": train_ids,
        "val_ids": val_ids,
    }
    (out_dir / "split.json").write_text(
        json.dumps(split_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    build_stats = {
        "schema_version": SCHEMA_VERSION,
        "total_tja": stats.total_tja,
        "included": stats.included,
        "skipped": stats.skipped,
        "skip_reasons": stats.skip_reasons,
        "train_count": stats.train_count,
        "val_count": stats.val_count,
        "events_by_difficulty": stats.total_events,
        "excluded_packs": sorted(EXCLUDED_PACKS),
    }
    (out_dir / "build_stats.json").write_text(
        json.dumps(build_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Sample export (trimmed events for readability)
    sample_out = sample_path or (_ROOT / "reports" / "unified_sample.json")
    sample_out.parent.mkdir(parents=True, exist_ok=True)
    sample = []
    for rec in included_records[:5]:
        slim = {**rec}
        slim["difficulties"] = {}
        for diff, data in rec["difficulties"].items():
            ev = data["events"]
            slim["difficulties"][diff] = {
                **{k: data[k] for k in ("level", "note_count", "balloon")},
                "events_head": ev[:6],
                "events_tail": ev[-3:] if len(ev) > 6 else [],
                "events_total": len(ev),
            }
        sample.append(slim)
    sample_out.write_text(json.dumps(sample, indent=2, ensure_ascii=False), encoding="utf-8")

    return stats


def main() -> int:
    stats = build_dataset()
    print(
        f"included {stats.included}/{stats.total_tja} "
        f"train={stats.train_count} val={stats.val_count} "
        f"skipped={stats.skipped}"
    )
    if stats.skip_reasons:
        print("skip reasons:", stats.skip_reasons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
