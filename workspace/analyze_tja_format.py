#!/usr/bin/env python3
"""Read-only .tja format survey for STEP_03. Writes reports/format_analysis_data.json"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / "dataset" / "ESE"
OUT = Path(__file__).resolve().parents[1] / "reports" / "format_analysis_data.json"

META_KEYS = re.compile(r"^([A-Z][A-Z0-9_]*)\s*:", re.M)
COURSE_RE = re.compile(r"^COURSE\s*:\s*(.+)$", re.I | re.M)
COMMAND_RE = re.compile(r"^#([A-Z][A-Z0-9_]*)\b", re.M)
NOTE_CHARS = set("0123456789ABF")
BRANCH_RE = re.compile(r"^#BRANCH", re.I | re.M)
PLAYER_RE = re.compile(r"^#P(\d+)", re.I | re.M)


def detect_encoding(path: Path) -> tuple[str, str | None]:
    raw = path.read_bytes()[:8192]
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return "utf-8-sig", raw.decode("utf-8-sig")[:4096]
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8", "cp932", "shift_jis", "euc_jp", "latin-1"):
        try:
            return enc, raw.decode(enc)[:4096]
        except UnicodeDecodeError:
            continue
    return "binary", None


def read_full(path: Path) -> tuple[str, str]:
    enc, _ = detect_encoding(path)
    return enc, path.read_text(encoding=enc, errors="replace")


def parse_courses(text: str) -> list[dict]:
    blocks = []
    # split on COURSE: lines
    parts = re.split(r"(?m)^COURSE\s*:", text)
    header = parts[0]
    for i, part in enumerate(parts[1:], 1):
        lines = part.splitlines()
        course_name = lines[0].strip() if lines else "?"
        body = "\n".join(lines[1:])
        start_m = re.search(r"(?m)^#START\b", body)
        end_m = re.search(r"(?m)^#END\b", body)
        notation = ""
        if start_m and end_m and end_m.start() > start_m.end():
            notation = body[start_m.end() : end_m.start()]
        blocks.append(
            {
                "course": course_name,
                "has_start": bool(start_m),
                "has_end": bool(end_m),
                "notation_len": len(notation),
                "commands": sorted(set(COMMAND_RE.findall(notation))),
                "branch": bool(BRANCH_RE.search(body)),
                "players": sorted(set(PLAYER_RE.findall(body))),
            }
        )
    return {"header": header, "courses": blocks}


def char_freq_in_notation(text: str) -> Counter:
    c = Counter()
    in_course = False
    in_start = False
    for line in text.splitlines():
        if re.match(r"^COURSE\s*:", line, re.I):
            in_course = True
            continue
        if in_course and re.match(r"^#START\b", line, re.I):
            in_start = True
            continue
        if in_start and re.match(r"^#END\b", line, re.I):
            in_start = False
            continue
        if in_start:
            for ch in line:
                if ch in NOTE_CHARS or ch in ", \t":
                    if ch in NOTE_CHARS:
                        c[ch] += 1
    return c


def sample_files() -> list[Path]:
    """Pick diverse samples: one per pack + extras for edge cases."""
    picks: list[Path] = []
    packs = sorted(p for p in DATASET.iterdir() if p.is_dir() and p.name != ".git")
    for pack in packs:
        tjas = sorted(pack.rglob("*.tja"))
        if tjas:
            picks.append(tjas[0])
            if len(tjas) > len(tjas) // 2:
                picks.append(tjas[len(tjas) // 2])
            picks.append(tjas[-1])
    # known edge cases
    extras = [
        DATASET / "09 Namco Original" / "wonderful ROUTINE" / "wonderful ROUTINE.tja",
        DATASET / "09 Namco Original" / "Yell Ex Machina" / "Yell Ex Machina (Anomaly).tja",
        DATASET / "11 Dan Dojo" / "01 Nijiiro 2022 Version" / "01 Nijiiro 2022 Fifth Kyuu" / "Nijiiro 2022 Fifth Kyuu.tja",
        DATASET / "08 Live Festival Mode" / "01 Debut Memorial Live -Red Version-" / "Debut Memorial Live -Red Version-.tja",
        DATASET / "10 Taiko Towers" / "Taiko Tower 01" / "Taiko Tower 1 Ama-kuchi.tja",
    ]
    seen = set()
    out = []
    for p in picks + extras:
        if p.exists() and p not in seen:
            seen.add(p)
            out.append(p)
    return out[:35]


def global_scan(limit: int = 500) -> dict:
    enc_counter: Counter = Counter()
    course_names: Counter = Counter()
    commands: Counter = Counter()
    note_chars: Counter = Counter()
    meta_keys: Counter = Counter()
    multi_course = 0
    has_branch = 0
    has_player = 0
    has_balloon = 0
    has_lyric_file = 0
    variable_bpm = 0
    n = 0
    for tja in DATASET.rglob("*.tja"):
        if ".git" in tja.parts:
            continue
        n += 1
        if n > limit:
            break
        enc, text = read_full(tja)
        enc_counter[enc] += 1
        meta_keys.update(META_KEYS.findall(text.split("#START")[0] if "#START" in text else text[:2000]))
        parsed = parse_courses(text)
        if len(parsed["courses"]) > 1:
            multi_course += 1
        for c in parsed["courses"]:
            course_names[c["course"]] += 1
            for cmd in c["commands"]:
                commands[cmd] += 1
            if c["branch"]:
                has_branch += 1
            if c["players"]:
                has_player += 1
        note_chars.update(char_freq_in_notation(text))
        if re.search(r"^BALLOON\s*:", text, re.I | re.M):
            has_balloon += 1
        if re.search(r"^LYRICS\s*:", text, re.I | re.M):
            has_lyric_file += 1
        if re.search(r"^#BPMCHANGE\b", text, re.I | re.M):
            variable_bpm += 1
    return {
        "files_scanned": n,
        "encodings": dict(enc_counter),
        "meta_keys": dict(meta_keys.most_common(40)),
        "course_names": dict(course_names.most_common(30)),
        "commands": dict(commands.most_common(30)),
        "note_char_freq": dict(note_chars.most_common(20)),
        "multi_course_files": multi_course,
        "courses_with_branch": has_branch,
        "courses_with_player": has_player,
        "files_with_balloon": has_balloon,
        "files_with_lyrics_ref": has_lyric_file,
        "files_with_bpmchange": variable_bpm,
    }


def compare_difficulties(path: Path) -> dict | None:
    enc, text = read_full(path)
    parsed = parse_courses(text)
    if len(parsed["courses"]) < 2:
        return None

    def extract_notes(notation_body: str) -> list[str]:
        notes = []
        for line in notation_body.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for ch in line:
                if ch in NOTE_CHARS and ch != "0":
                    notes.append(ch)
        return notes

    rel = path.relative_to(DATASET).as_posix()
    courses = parsed["courses"]
    # get notation per course - re-parse simply
    parts = re.split(r"(?m)^COURSE\s*:", text)
    stats = []
    for part in parts[1:]:
        lines = part.splitlines()
        name = lines[0].strip()
        body = "\n".join(lines[1:])
        m1 = re.search(r"(?m)^#START\b", body)
        m2 = re.search(r"(?m)^#END\b", body)
        if not (m1 and m2):
            continue
        notation = body[m1.end() : m2.start()]
        non_zero = sum(1 for ch in notation if ch in NOTE_CHARS and ch != "0")
        measures = notation.count(",")
        stats.append({"course": name, "non_zero_notes": non_zero, "commas": measures})
    return {"file": rel, "encoding": enc, "courses": stats}


def main():
    samples = []
    for path in sample_files():
        enc, text = read_full(path)
        rel = path.relative_to(DATASET).as_posix()
        parsed = parse_courses(text)
        header_text = parsed["header"]
        meta = {}
        for m in re.finditer(r"^([A-Z][A-Z0-9_]*)\s*:\s*(.*)$", header_text, re.M):
            k, v = m.group(1), m.group(2).strip()
            if k not in meta:
                meta[k] = v
        samples.append(
            {
                "file": rel,
                "encoding": enc,
                "size_bytes": path.stat().st_size,
                "meta": meta,
                "course_count": len(parsed["courses"]),
                "courses": parsed["courses"],
            }
        )

    diff_comparisons = []
    for path in sample_files()[:15]:
        dc = compare_difficulties(path)
        if dc:
            diff_comparisons.append(dc)

    report = {
        "global_scan": global_scan(3048),
        "samples": samples,
        "difficulty_density_samples": diff_comparisons,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT} ({len(samples)} samples)")


if __name__ == "__main__":
    main()
