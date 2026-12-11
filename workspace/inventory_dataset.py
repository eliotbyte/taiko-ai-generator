#!/usr/bin/env python3
"""Reproducible inventory of dataset/ESE. Read-only on dataset/."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATASET_ROOT = Path(__file__).resolve().parents[1] / "dataset" / "ESE"
AUDIO_EXTS = {".ogg", ".mp3", ".wav", ".flac"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CHART_EXTS = {".tja"}
WAVE_RE = re.compile(r"^WAVE\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def iter_files(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and ".git" not in p.parts:
            yield p


def read_text_head(path: Path, nbytes: int = 4096) -> str | None:
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "latin-1"):
        try:
            with path.open("r", encoding=enc) as f:
                return f.read(nbytes)
        except (UnicodeDecodeError, OSError):
            continue
    return None


def parse_wave(path: Path) -> str | None:
    head = read_text_head(path)
    if not head:
        return None
    m = WAVE_RE.search(head)
    return m.group(1).strip() if m else None


def song_folder(path: Path) -> Path:
    return path.parent


def main() -> int:
    if not DATASET_ROOT.is_dir():
        print(f"Missing dataset root: {DATASET_ROOT}", file=sys.stderr)
        return 1

    packs = sorted(
        p for p in DATASET_ROOT.iterdir() if p.is_dir() and p.name != ".git"
    )

    ext_counts: Counter[str] = Counter()
    pack_stats: dict[str, dict] = {}
    song_dirs: set[Path] = set()
    tja_files: list[Path] = []
    audio_files: list[Path] = []

    for f in iter_files(DATASET_ROOT):
        ext = f.suffix.lower()
        ext_counts[ext or "(no ext)"] += 1
        rel_pack = f.relative_to(DATASET_ROOT).parts[0] if f != DATASET_ROOT else ""
        if rel_pack:
            pack_stats.setdefault(rel_pack, defaultdict(int))
            pack_stats[rel_pack][ext or "(no ext)"] += 1
        if ext in CHART_EXTS:
            tja_files.append(f)
            song_dirs.add(song_folder(f))
        if ext in AUDIO_EXTS:
            audio_files.append(f)

    # Pairing: each .tja WAVE: -> expected audio in same folder
    paired = 0
    missing_audio: list[dict] = []
    unreadable_tja: list[str] = []
    wave_parse_fail: list[str] = []

    for tja in tja_files:
        rel = tja.relative_to(DATASET_ROOT).as_posix()
        wave = parse_wave(tja)
        if wave is None:
            if read_text_head(tja) is None:
                unreadable_tja.append(rel)
            else:
                wave_parse_fail.append(rel)
            continue
        audio_path = tja.parent / wave
        if audio_path.is_file():
            paired += 1
        else:
            # try basename match case-insensitive
            matches = [a for a in tja.parent.iterdir() if a.name.lower() == wave.lower()]
            if matches:
                paired += 1
            else:
                missing_audio.append(
                    {"tja": rel, "wave": wave, "folder": tja.parent.relative_to(DATASET_ROOT).as_posix()}
                )

    audio_by_folder: dict[str, list[str]] = defaultdict(list)
    for a in audio_files:
        audio_by_folder[a.parent.relative_to(DATASET_ROOT).as_posix()].append(a.name)

    orphaned_audio: list[dict] = []
    referenced_waves: set[tuple[str, str]] = set()
    for tja in tja_files:
        wave = parse_wave(tja)
        if wave:
            folder = tja.parent.relative_to(DATASET_ROOT).as_posix()
            referenced_waves.add((folder, wave.lower()))

    for a in audio_files:
        folder = a.parent.relative_to(DATASET_ROOT).as_posix()
        if (folder, a.name.lower()) not in referenced_waves:
            # check if any tja in folder references it
            folder_tjas = [t for t in tja_files if t.parent == a.parent]
            if not folder_tjas:
                orphaned_audio.append({"audio": a.relative_to(DATASET_ROOT).as_posix(), "reason": "no_tja_in_folder"})
            else:
                orphaned_audio.append({"audio": a.relative_to(DATASET_ROOT).as_posix(), "reason": "not_referenced_by_wave"})

    # Songs ~= unique song folders with at least one .tja
    songs_with_tja = len(song_dirs)

    # Sample structure: one example per pack
    examples: dict[str, str] = {}
    for pack in packs:
        for tja in sorted(pack.rglob("*.tja")):
            examples[pack.name] = str(tja.relative_to(DATASET_ROOT))
            break

    report = {
        "dataset_root": str(DATASET_ROOT),
        "pack_count": len(packs),
        "pack_names": [p.name for p in packs],
        "song_folders_with_tja": songs_with_tja,
        "tja_count": len(tja_files),
        "audio_count": len(audio_files),
        "extension_counts": dict(ext_counts.most_common()),
        "pack_extension_counts": {k: dict(v) for k, v in sorted(pack_stats.items())},
        "tja_audio_pairing": {
            "paired_or_case_matched": paired,
            "missing_audio": len(missing_audio),
            "unreadable_tja": len(unreadable_tja),
            "wave_parse_fail": len(wave_parse_fail),
        },
        "missing_audio_samples": missing_audio[:30],
        "orphaned_audio_count": len(orphaned_audio),
        "orphaned_audio_samples": orphaned_audio[:30],
        "unreadable_tja_samples": unreadable_tja[:10],
        "wave_parse_fail_samples": wave_parse_fail[:10],
        "example_tja_per_pack": examples,
    }

    out_path = Path(__file__).resolve().parents[1] / "reports" / "dataset_inventory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = (
        f"packs={report['pack_count']} songs={report['song_folders_with_tja']} "
        f"tja={report['tja_count']} audio={report['audio_count']} "
        f"paired={report['tja_audio_pairing']['paired_or_case_matched']} "
        f"missing_audio={report['tja_audio_pairing']['missing_audio']}"
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
