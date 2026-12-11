#!/usr/bin/env python3
"""Dataset-wide statistics (shallow .tja parse). Writes reports/dataset_statistics.json"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from mutagen.oggvorbis import OggVorbis

DATASET = Path(__file__).resolve().parents[1] / "dataset" / "ESE"
OUT_JSON = Path(__file__).resolve().parents[1] / "reports" / "dataset_statistics.json"

NOTE_CHARS = set("0123456789ABF")
STANDARD_COURSES = ("Easy", "Normal", "Hard", "Oni")
NOTE_TYPE_MAP = {
    "1": "don",
    "2": "ka",
    "3": "don_big",
    "4": "ka_big",
    "5": "roll_start",
    "6": "roll_big_start",
    "7": "balloon_start",
    "8": "roll_end",
    "9": "balloon_big_start",
    "A": "don_2p",
    "B": "ka_2p",
    "F": "hidden",
}

WAVE_RE = re.compile(r"^WAVE\s*:\s*(.+)$", re.I | re.M)
BPM_RE = re.compile(r"^BPM\s*:\s*(.+)$", re.I | re.M)
LEVEL_RE = re.compile(r"^LEVEL\s*:\s*(\d+)", re.I | re.M)
COMMENT_RE = re.compile(r"//.*$")


def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp932", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def normalize_course(name: str) -> str:
    n = name.strip()
    low = n.lower()
    for std in STANDARD_COURSES:
        if low == std.lower():
            return std
    return n


def parse_header(text: str) -> dict:
    header = text.split("#START")[0] if "#START" in text else text[:3000]
    bpm_m = BPM_RE.search(header)
    wave_m = WAVE_RE.search(header)
    bpm = None
    if bpm_m:
        try:
            bpm = float(bpm_m.group(1).strip())
        except ValueError:
            pass
    return {
        "bpm": bpm,
        "wave": wave_m.group(1).strip() if wave_m else None,
        "has_bpmchange": bool(re.search(r"^#BPMCHANGE\b", text, re.I | re.M)),
    }


def strip_comments(notation: str) -> str:
    lines = []
    for line in notation.splitlines():
        lines.append(COMMENT_RE.sub("", line))
    return "\n".join(lines)


def split_courses(text: str) -> list[dict]:
    parts = re.split(r"(?m)^COURSE\s*:", text)
    courses = []
    for part in parts[1:]:
        lines = part.splitlines()
        if not lines:
            continue
        raw_name = lines[0].strip()
        body = "\n".join(lines[1:])
        start_m = re.search(r"(?m)^#START\b", body)
        end_m = re.search(r"(?m)^#END\b", body)
        notation = ""
        if start_m and end_m and end_m.start() > start_m.start():
            notation = strip_comments(body[start_m.end() : end_m.start()])
        level_m = LEVEL_RE.search(body[:500])
        level = int(level_m.group(1)) if level_m else None
        note_counts = Counter()
        for ch in notation:
            if ch in NOTE_CHARS and ch != "0":
                note_counts[ch] += 1
        measures = split_measures(notation)
        courses.append(
            {
                "course": normalize_course(raw_name),
                "raw_course": raw_name,
                "level": level,
                "notation_chars": len(notation),
                "measure_count": len(measures),
                "note_count": sum(note_counts.values()),
                "note_by_char": dict(note_counts),
                "measures": measures,
                "has_branch": bool(re.search(r"^#BRANCH", body, re.I | re.M)),
            }
        )
    return courses


def split_measures(notation: str) -> list[str]:
    """Return list of measure strings (content between commas, commands stripped per line)."""
    measures: list[str] = []
    buf: list[str] = []
    for line in notation.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        # may contain inline comma
        while "," in line:
            before, line = line.split(",", 1)
            buf.append(before)
            measures.append("".join(buf))
            buf = []
        if line:
            buf.append(line)
    if buf:
        measures.append("".join(buf))
    return measures


def measure_hit_positions(measure: str) -> set[int]:
    return {i for i, ch in enumerate(measure) if ch in NOTE_CHARS and ch != "0"}


def audio_duration_sec(tja_path: Path, wave_name: str | None) -> float | None:
    if not wave_name:
        return None
    audio = tja_path.parent / wave_name
    if not audio.is_file():
        matches = list(tja_path.parent.glob(wave_name))
        if not matches:
            ci = [p for p in tja_path.parent.iterdir() if p.name.lower() == wave_name.lower()]
            if not ci:
                return None
            audio = ci[0]
        else:
            audio = matches[0]
    try:
        return float(OggVorbis(audio).info.length)
    except Exception:
        return None


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 4)
    return round(s[f] + (s[c] - s[f]) * (k - f), 4)


def summarize(vals: list[float]) -> dict:
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "mean": round(statistics.mean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "p10": percentile(vals, 10),
        "p90": percentile(vals, 90),
        "p95": percentile(vals, 95),
        "p99": percentile(vals, 99),
    }


def main() -> None:
    pack = lambda p: p.relative_to(DATASET).parts[0] if len(p.relative_to(DATASET).parts) else "?"

    all_charts: list[dict] = []
    files_meta: list[dict] = []
    type_totals: Counter = Counter()
    course_name_counts: Counter = Counter()
    level_by_course: dict[str, list[int]] = defaultdict(list)
    bpm_values: list[float] = []
    missing_audio: list[str] = []

    # per-file multi-diff
    full_quad_files = 0
    overlap_easy_normal: list[float] = []
    overlap_normal_hard: list[float] = []
    comma_match_quad: list[float] = []
    density_ratios_en: list[float] = []
    density_ratios_nh: list[float] = []
    density_ratios_ho: list[float] = []

    per_pack_charts: dict[str, list[dict]] = defaultdict(list)

    for tja in sorted(DATASET.rglob("*.tja")):
        if ".git" in tja.parts:
            continue
        rel = tja.relative_to(DATASET).as_posix()
        pack_name = pack(tja)
        text = read_text(tja)
        header = parse_header(text)
        courses = split_courses(text)
        duration = audio_duration_sec(tja, header["wave"])
        if header["wave"] and duration is None:
            missing_audio.append(rel)

        course_by_name = {c["course"]: c for c in courses}
        std_present = [c for c in STANDARD_COURSES if c in course_by_name]
        if set(STANDARD_COURSES) <= set(course_by_name):
            full_quad_files += 1
            easy_m = course_by_name["Easy"]["measures"]
            norm_m = course_by_name["Normal"]["measures"]
            hard_m = course_by_name["Hard"]["measures"]
            oni_m = course_by_name["Oni"]["measures"]
            # comma / measure alignment
            n = min(len(easy_m), len(norm_m), len(hard_m), len(oni_m))
            if n > 0:
                comma_match_quad.append(
                    sum(
                        1
                        for i in range(n)
                        if len({len(easy_m[i]), len(norm_m[i]), len(hard_m[i]), len(oni_m[i])}) == 1
                    )
                    / n
                )
            # overlap easy in normal
            m = min(len(easy_m), len(norm_m))
            if m:
                hits = []
                for i in range(m):
                    e = measure_hit_positions(easy_m[i])
                    if not e:
                        continue
                    n_pos = measure_hit_positions(norm_m[i])
                    hits.append(len(e & n_pos) / len(e))
                if hits:
                    overlap_easy_normal.append(statistics.mean(hits))
            m = min(len(norm_m), len(hard_m))
            if m:
                hits = []
                for i in range(m):
                    e = measure_hit_positions(norm_m[i])
                    if not e:
                        continue
                    h_pos = measure_hit_positions(hard_m[i])
                    hits.append(len(e & h_pos) / len(e))
                if hits:
                    overlap_normal_hard.append(statistics.mean(hits))
            e_n = course_by_name["Easy"]["note_count"]
            n_n = course_by_name["Normal"]["note_count"]
            h_n = course_by_name["Hard"]["note_count"]
            o_n = course_by_name["Oni"]["note_count"]
            if e_n > 0:
                density_ratios_en.append(n_n / e_n)
            if n_n > 0:
                density_ratios_nh.append(h_n / n_n)
            if h_n > 0:
                density_ratios_ho.append(o_n / h_n)

        if header["bpm"] is not None:
            bpm_values.append(header["bpm"])

        files_meta.append(
            {
                "file": rel,
                "pack": pack_name,
                "bpm": header["bpm"],
                "has_bpmchange": header["has_bpmchange"],
                "duration_sec": round(duration, 3) if duration else None,
                "course_count": len(courses),
                "standard_courses": std_present,
            }
        )

        for c in courses:
            course_name_counts[c["course"]] += 1
            if c["level"] is not None:
                level_by_course[c["course"]].append(c["level"])
            for ch, cnt in c["note_by_char"].items():
                type_totals[ch] += cnt
            nps = None
            if duration and duration > 0:
                nps = c["note_count"] / duration
            chart = {
                "file": rel,
                "pack": pack_name,
                "course": c["course"],
                "level": c["level"],
                "bpm": header["bpm"],
                "has_bpmchange": header["has_bpmchange"],
                "duration_sec": round(duration, 3) if duration else None,
                "notation_chars": c["notation_chars"],
                "measure_count": c["measure_count"],
                "note_count": c["note_count"],
                "notes_per_sec": round(nps, 4) if nps is not None else None,
                "has_branch": c["has_branch"],
            }
            all_charts.append(chart)
            per_pack_charts[pack_name].append(chart)

    # distributions
    note_counts = [c["note_count"] for c in all_charts]
    measures = [c["measure_count"] for c in all_charts]
    durations = [c["duration_sec"] for c in all_charts if c["duration_sec"]]
    nps_vals = [c["notes_per_sec"] for c in all_charts if c["notes_per_sec"] is not None]
    levels = [c["level"] for c in all_charts if c["level"] is not None]

    # per standard course
    per_course = {}
    for std in list(STANDARD_COURSES) + ["Edit", "Dan", "Tower"]:
        subset = [c for c in all_charts if c["course"] == std]
        if not subset:
            continue
        per_course[std] = {
            "chart_count": len(subset),
            "note_count": summarize([c["note_count"] for c in subset]),
            "measure_count": summarize([c["measure_count"] for c in subset]),
            "notes_per_sec": summarize([c["notes_per_sec"] for c in subset if c["notes_per_sec"]]),
            "level": summarize([c["level"] for c in subset if c["level"]]),
        }

    # note type ratios (collapse to families)
    type_family = Counter()
    for ch, cnt in type_totals.items():
        fam = NOTE_TYPE_MAP.get(ch, ch)
        type_family[fam] += cnt
    total_notes = sum(type_family.values())

    # outliers
    outliers_dense = sorted(
        [c for c in all_charts if c["notes_per_sec"] and c["notes_per_sec"] > 15],
        key=lambda x: x["notes_per_sec"],
        reverse=True,
    )[:15]
    outliers_sparse = sorted(
        [c for c in all_charts if c["notes_per_sec"] is not None and c["notes_per_sec"] < 0.3],
        key=lambda x: x["notes_per_sec"],
    )[:15]
    outliers_bpm = [
        f for f in files_meta if f["bpm"] is not None and (f["bpm"] < 50 or f["bpm"] > 280)
    ][:20]
    zero_notes = [c for c in all_charts if c["note_count"] == 0][:20]

    # per-pack summary
    pack_summary = {}
    for pname, charts in sorted(per_pack_charts.items()):
        pack_summary[pname] = {
            "chart_count": len(charts),
            "file_count": len({c["file"] for c in charts}),
            "note_count_median": round(
                statistics.median([c["note_count"] for c in charts]), 1
            ),
            "full_quad_files": sum(
                1
                for f in {c["file"] for c in charts}
                if set(STANDARD_COURSES)
                <= {x["course"] for x in charts if x["file"] == f}
            ),
        }

    report = {
        "totals": {
            "tja_files": len(files_meta),
            "chart_blocks": len(all_charts),
            "charts_with_audio_duration": len(durations),
            "missing_audio_for_wave": len(missing_audio),
        },
        "difficulty_distribution": dict(course_name_counts.most_common()),
        "standard_course_stats": per_course,
        "multi_difficulty": {
            "files_with_full_easy_normal_hard_oni": full_quad_files,
            "pct_files_full_quad": round(100 * full_quad_files / len(files_meta), 2),
            "measure_width_match_rate": summarize(comma_match_quad),
            "easy_position_overlap_in_normal": summarize(overlap_easy_normal),
            "normal_position_overlap_in_hard": summarize(overlap_normal_hard),
            "note_count_ratio_normal_per_easy": summarize(density_ratios_en),
            "note_count_ratio_hard_per_normal": summarize(density_ratios_nh),
            "note_count_ratio_oni_per_hard": summarize(density_ratios_ho),
        },
        "bpm": summarize(bpm_values),
        "bpm_variable_files": sum(1 for f in files_meta if f["has_bpmchange"]),
        "song_duration_sec": summarize(durations),
        "chart_note_count": summarize(note_counts),
        "chart_measure_count": summarize(measures),
        "chart_level": summarize([float(x) for x in levels]),
        "notes_per_second": summarize(nps_vals),
        "note_type_ratios": {
            k: round(100 * v / total_notes, 2) for k, v in type_family.most_common()
        },
        "note_type_raw_counts": dict(type_totals.most_common()),
        "per_pack": pack_summary,
        "outliers": {
            "densest_notes_per_sec": outliers_dense,
            "sparsest_notes_per_sec": outliers_sparse,
            "unusual_bpm_files": outliers_bpm,
            "zero_note_charts": zero_notes,
        },
        "missing_audio_samples": missing_audio[:10],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(
        f"charts={len(all_charts)} full_quad={full_quad_files} "
        f"median_nps={report['notes_per_second'].get('median')}"
    )


if __name__ == "__main__":
    main()
