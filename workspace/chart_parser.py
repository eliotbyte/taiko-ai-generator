#!/usr/bin/env python3
"""
Parse Taiko `.tja` chart files into timed note events.

API
---
parse_file(path: Path) -> ParseResult
parse_string(text: str, *, source: str = "<string>") -> ParseResult

ParseResult.song: Song with .metadata and .courses[]
Course.events: list[NoteEvent] sorted by time_ms
NoteEvent: time_ms, note_type (NoteType enum), raw_char, flags (gogo, scroll)

Timing model (PyTaiko-compatible):
  ms_per_measure = 60000 * (measure_num/measure_den) * 4 / bpm
  slot_ms = ms_per_measure / chars_in_measure
  time_ms = -OFFSET_ms + accumulated_chart_ms   (seconds on the audio file timeline;
  TJA OFFSET:-1.7 means the first measure starts 1.7 s into the audio)

Branch handling: default path ``N`` (#N section only; #E/#M content skipped).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

NOTE_CHARS = frozenset("0123456789ABF")
STANDARD_COURSES = frozenset({"Easy", "Normal", "Hard", "Oni"})
COMMENT_RE = re.compile(r"//.*$")
META_LINE_RE = re.compile(r"^([A-Z][A-Z0-9_]*)\s*:\s*(.*)$", re.I)
COMMAND_RE = re.compile(r"^#([A-Z][A-Z0-9_]*)\s*(.*)$", re.I)


class NoteType(str, Enum):
    REST = "rest"
    DON = "don"
    KA = "ka"
    DON_BIG = "don_big"
    KA_BIG = "ka_big"
    ROLL_START = "roll_start"
    ROLL_BIG_START = "roll_big_start"
    BALLOON_START = "balloon_start"
    ROLL_END = "roll_end"
    BALLOON_BIG_START = "balloon_big_start"
    DON_2P = "don_2p"
    KA_2P = "ka_2p"
    HIDDEN = "hidden"
    UNKNOWN = "unknown"

    @classmethod
    def from_char(cls, ch: str) -> NoteType:
        return _CHAR_TO_TYPE.get(ch, cls.UNKNOWN)


_CHAR_TO_TYPE: dict[str, NoteType] = {
    "0": NoteType.REST,
    "1": NoteType.DON,
    "2": NoteType.KA,
    "3": NoteType.DON_BIG,
    "4": NoteType.KA_BIG,
    "5": NoteType.ROLL_START,
    "6": NoteType.ROLL_BIG_START,
    "7": NoteType.BALLOON_START,
    "8": NoteType.ROLL_END,
    "9": NoteType.BALLOON_BIG_START,
    "A": NoteType.DON_2P,
    "B": NoteType.KA_2P,
    "F": NoteType.HIDDEN,
}


@dataclass
class NoteEvent:
    time_ms: float
    note_type: NoteType
    raw_char: str
    gogo: bool = False
    scroll: float = 1.0
    bpm: float = 120.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_ms": round(self.time_ms, 3),
            "type": self.note_type.value,
            "char": self.raw_char,
            "gogo": self.gogo,
            "scroll": self.scroll,
            "bpm": round(self.bpm, 3),
        }


@dataclass
class Course:
    name: str
    raw_name: str
    level: int | None
    balloon: list[int]
    events: list[NoteEvent]
    metadata: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def note_count(self) -> int:
        return sum(1 for e in self.events if e.note_type != NoteType.REST)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "raw_name": self.raw_name,
            "level": self.level,
            "balloon": self.balloon,
            "note_count": self.note_count,
            "event_count": len(self.events),
            "metadata": self.metadata,
            "warnings": self.warnings,
            "events_sample": [e.to_dict() for e in self.events[:8]],
        }


@dataclass
class SongMetadata:
    title: str | None = None
    subtitle: str | None = None
    bpm: float | None = None
    wave: str | None = None
    offset_sec: float = 0.0
    demostart_sec: float | None = None
    extra: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "subtitle": self.subtitle,
            "bpm": self.bpm,
            "wave": self.wave,
            "offset_sec": self.offset_sec,
            "demostart_sec": self.demostart_sec,
            "extra": self.extra,
        }


@dataclass
class Song:
    source: str
    metadata: SongMetadata
    courses: list[Course]

    def course(self, name: str) -> Course | None:
        key = name.lower()
        for c in self.courses:
            if c.name.lower() == key:
                return c
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "metadata": self.metadata.to_dict(),
            "courses": [c.to_dict() for c in self.courses],
        }


@dataclass
class ParseResult:
    song: Song | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.song is not None and not self.errors


def read_tja_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def normalize_course_name(name: str) -> str:
    n = name.strip()
    for std in ("Easy", "Normal", "Hard", "Oni"):
        if n.lower() == std.lower():
            return std
    return n


def ms_per_measure(bpm: float, measure_num: int, measure_den: int) -> float:
    if bpm <= 0:
        return 0.0
    time_sig = measure_num / measure_den
    return 60000.0 * time_sig * 4.0 / bpm


def parse_metadata_block(text: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        m = META_LINE_RE.match(line)
        if m:
            meta[m.group(1).upper()] = m.group(2).strip()
    return meta


def build_song_metadata(global_meta: dict[str, str]) -> SongMetadata:
    bpm = None
    if "BPM" in global_meta:
        try:
            bpm = float(global_meta["BPM"])
        except ValueError:
            pass
    offset = 0.0
    if "OFFSET" in global_meta:
        try:
            offset = float(global_meta["OFFSET"])
        except ValueError:
            pass
    demostart = None
    if "DEMOSTART" in global_meta:
        try:
            demostart = float(global_meta["DEMOSTART"])
        except ValueError:
            pass
    known = {"TITLE", "SUBTITLE", "BPM", "WAVE", "OFFSET", "DEMOSTART"}
    extra = {k: v for k, v in global_meta.items() if k not in known}
    return SongMetadata(
        title=global_meta.get("TITLE"),
        subtitle=global_meta.get("SUBTITLE"),
        bpm=bpm,
        wave=global_meta.get("WAVE"),
        offset_sec=offset,
        demostart_sec=demostart,
        extra=extra,
    )


def parse_balloon(value: str | None) -> list[int]:
    if not value:
        return []
    out = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            continue
    return out


@dataclass(frozen=True)
class BpmSegment:
    """BPM constant from *start_sec* until the next segment (chart audio timeline)."""

    start_sec: float
    bpm: float


@dataclass
class _NotationState:
    bpm: float
    measure_num: int = 4
    measure_den: int = 4
    chart_ms: float = 0.0
    scroll: float = 1.0
    gogo: bool = False
    delay_pending: float = 0.0
    in_branch: bool = False
    skip_branch: bool = False
    measure_segments: list[str] = field(default_factory=list)

    def time_sig(self) -> float:
        return self.measure_num / self.measure_den


class NotationParser:
    """Convert #START…#END body to NoteEvent list."""

    def __init__(self, initial_bpm: float, offset_sec: float, branch: str = "N"):
        # TJA OFFSET is the negated audio time of the first measure.
        self.offset_sec = offset_sec
        self.offset_ms = -offset_sec * 1000.0
        self.initial_bpm = initial_bpm
        self.branch = branch.upper()
        self.state = _NotationState(bpm=initial_bpm)
        self.events: list[NoteEvent] = []
        self.warnings: list[str] = []
        self.bpm_timeline: list[BpmSegment] = [
            BpmSegment(start_sec=-offset_sec, bpm=initial_bpm)
        ]

    def parse(self, notation: str) -> list[NoteEvent]:
        for raw_line in notation.splitlines():
            line = COMMENT_RE.sub("", raw_line).strip()
            if not line:
                continue
            if line.startswith("#"):
                self._handle_command(line)
                continue
            if self.state.skip_branch:
                continue
            self._handle_note_line(line)
        if self.state.measure_segments:
            self._flush_measure()
        return self.events

    def _handle_command(self, line: str) -> None:
        m = COMMAND_RE.match(line)
        if not m:
            self.warnings.append(f"unrecognized command: {line}")
            return
        cmd = m.group(1).upper()
        if cmd == "SCROL":
            cmd = "SCROLL"
        arg = m.group(2).strip()

        if cmd == "MEASURE":
            parts = arg.split("/")
            if len(parts) == 2:
                try:
                    self.state.measure_num = int(parts[0])
                    self.state.measure_den = int(parts[1])
                except ValueError:
                    self.warnings.append(f"bad #MEASURE: {arg}")
            return

        if cmd == "BPMCHANGE":
            try:
                new_bpm = float(arg)
                t_sec = (self.offset_ms + self.state.chart_ms) / 1000.0
                if not self.bpm_timeline or self.bpm_timeline[-1].bpm != new_bpm:
                    self.bpm_timeline.append(BpmSegment(start_sec=t_sec, bpm=new_bpm))
                self.state.bpm = new_bpm
            except ValueError:
                self.warnings.append(f"bad #BPMCHANGE: {arg}")
            return

        if cmd == "DELAY":
            try:
                self.state.delay_pending += float(arg) * 1000.0
            except ValueError:
                self.warnings.append(f"bad #DELAY: {arg}")
            return

        if cmd == "SCROLL":
            try:
                self.state.scroll = float(arg)
            except ValueError:
                self.warnings.append(f"bad #SCROLL: {arg}")
            return

        if cmd == "GOGOSTART":
            self.state.gogo = True
            return
        if cmd == "GOGOEND":
            self.state.gogo = False
            return

        if cmd == "BRANCHSTART":
            self.state.in_branch = True
            self.state.skip_branch = False
            return
        if cmd == "BRANCHEND":
            self.state.in_branch = False
            self.state.skip_branch = False
            return
        if cmd in ("N", "E", "M"):
            if self.state.in_branch:
                self.state.skip_branch = cmd != self.branch
            return

        if cmd in ("BARLINEON", "BARLINEOFF", "SECTION", "LYRIC", "NEXTSONG", "LEVELHOLD"):
            return

        if cmd.startswith("BRANCH"):
            return

    def _handle_note_line(self, line: str) -> None:
        while "," in line:
            before, line = line.split(",", 1)
            if before:
                self.state.measure_segments.append(before)
            self._flush_measure()
        if line:
            self.state.measure_segments.append(line)

    def _flush_measure(self) -> None:
        segs = self.state.measure_segments
        self.state.measure_segments = []
        bar_len = sum(len(s) for s in segs)
        ms_meas = ms_per_measure(self.state.bpm, self.state.measure_num, self.state.measure_den)

        if bar_len == 0:
            if self.state.delay_pending:
                self.state.chart_ms += self.state.delay_pending
                self.state.delay_pending = 0.0
            self.state.chart_ms += ms_meas
            return

        inc = ms_meas / bar_len
        for seg in segs:
            for ch in seg:
                if ch not in NOTE_CHARS:
                    self.warnings.append(f"ignored char {ch!r}")
                    self.state.chart_ms += inc
                    continue
                if self.state.delay_pending:
                    self.state.chart_ms += self.state.delay_pending
                    self.state.delay_pending = 0.0

                ntype = NoteType.from_char(ch)
                if ntype != NoteType.REST:
                    self.events.append(
                        NoteEvent(
                            time_ms=self.offset_ms + self.state.chart_ms,
                            note_type=ntype,
                            raw_char=ch,
                            gogo=self.state.gogo,
                            scroll=self.state.scroll,
                            bpm=self.state.bpm,
                        )
                    )
                self.state.chart_ms += inc


def parse_bpm_timeline(
    notation: str, initial_bpm: float, offset_sec: float, branch: str = "N"
) -> list[BpmSegment]:
    """Walk notation commands and return piecewise-constant BPM segments."""
    parser = NotationParser(initial_bpm, offset_sec, branch)
    parser.parse(notation)
    return parser.bpm_timeline


def bpm_timeline_from_file(
    path: Path | str,
    *,
    course_preference: tuple[str, ...] = ("Oni", "Hard", "Normal", "Easy"),
) -> list[BpmSegment]:
    """Extract BPM segments from a `.tja` file (prefers denser Oni notation)."""
    text = read_tja_text(Path(path))
    parts = re.split(r"(?m)^COURSE\s*:", text)
    global_meta = parse_metadata_block(parts[0])
    song_meta = build_song_metadata(global_meta)
    if song_meta.bpm is None or song_meta.bpm <= 0:
        return []

    best: list[BpmSegment] = []
    fallback: list[BpmSegment] = []

    for part in parts[1:]:
        lines = part.splitlines()
        if not lines:
            continue
        raw_name = normalize_course_name(lines[0].strip())
        body = "\n".join(lines[1:])
        notation = extract_notation(body)
        if not notation:
            continue
        timeline = parse_bpm_timeline(notation, song_meta.bpm, song_meta.offset_sec)
        if raw_name in course_preference and len(timeline) > len(best):
            best = timeline
        if len(timeline) > len(fallback):
            fallback = timeline

    return best or fallback


def extract_notation(course_body: str) -> str | None:
    start = re.search(r"(?m)^#START\b", course_body)
    end = re.search(r"(?m)^#END\b", course_body)
    if not start or not end or end.start() <= start.end():
        return None
    return course_body[start.end() : end.start()]


def parse_string(text: str, *, source: str = "<string>") -> ParseResult:
    errors: list[str] = []
    warnings: list[str] = []

    if not text.strip():
        return ParseResult(None, errors=["empty file"], warnings=warnings)

    parts = re.split(r"(?m)^COURSE\s*:", text)
    global_meta = parse_metadata_block(parts[0])
    song_meta = build_song_metadata(global_meta)

    if song_meta.bpm is None or song_meta.bpm <= 0:
        errors.append("missing or invalid BPM")
        return ParseResult(None, errors=errors, warnings=warnings)

    courses: list[Course] = []
    for part in parts[1:]:
        lines = part.splitlines()
        if not lines:
            continue
        raw_name = lines[0].strip()
        body = "\n".join(lines[1:])
        course_meta = parse_metadata_block(body[:2000])
        notation_raw = extract_notation(body)
        if notation_raw is None:
            warnings.append(f"course {raw_name!r}: missing #START/#END")
            notation_raw = ""

        np = NotationParser(song_meta.bpm, song_meta.offset_sec)
        events = np.parse(notation_raw)
        warnings.extend(f"course {raw_name}: {w}" for w in np.warnings)

        level = None
        if "LEVEL" in course_meta:
            try:
                level = int(course_meta["LEVEL"].split(",")[0])
            except ValueError:
                pass

        courses.append(
            Course(
                name=normalize_course_name(raw_name),
                raw_name=raw_name,
                level=level,
                balloon=parse_balloon(course_meta.get("BALLOON")),
                events=sorted(events, key=lambda e: e.time_ms),
                metadata=course_meta,
                warnings=list(np.warnings),
            )
        )

    if not courses:
        errors.append("no COURSE blocks found")
        return ParseResult(None, errors=errors, warnings=warnings)

    return ParseResult(
        Song(source=source, metadata=song_meta, courses=courses),
        errors=errors,
        warnings=warnings,
    )


def parse_file(path: Path | str) -> ParseResult:
    p = Path(path)
    try:
        text = read_tja_text(p)
    except OSError as e:
        return ParseResult(None, errors=[f"read error: {e}"])
    return parse_string(text, source=str(p))


def overlap_at_ms(
    lower: Course, higher: Course, tolerance_ms: float = 5.0
) -> dict[str, float]:
    """Fraction of lower-diff note times matched in higher-diff (cascade metric)."""
    if not lower.events or not higher.events:
        return {"matched": 0.0, "total": 0.0, "rate": 0.0}
    higher_times = [e.time_ms for e in higher.events if e.note_type != NoteType.REST]
    higher_times.sort()
    matched = 0
    for e in lower.events:
        if e.note_type == NoteType.REST:
            continue
        t = e.time_ms
        if any(abs(ht - t) <= tolerance_ms for ht in higher_times):
            matched += 1
    total = sum(1 for e in lower.events if e.note_type != NoteType.REST)
    rate = matched / total if total else 0.0
    return {"matched": matched, "total": float(total), "rate": rate}


def validate_dataset(
    root: Path,
    *,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Parse all .tja under root; return summary dict."""
    root = Path(root)
    successes: list[str] = []
    failures: list[dict[str, Any]] = []
    warn_counts: Counter = Counter()
    course_counts: Counter = Counter()
    overlap_easy_normal: list[float] = []

    for tja in sorted(root.rglob("*.tja")):
        if ".git" in tja.parts:
            continue
        rel = tja.relative_to(root).as_posix()
        result = parse_file(tja)
        if not result.ok:
            failures.append({"file": rel, "errors": result.errors})
            continue
        successes.append(rel)
        for w in result.warnings:
            warn_counts[w.split(":")[0]] += 1
        assert result.song
        for c in result.song.courses:
            course_counts[c.name] += 1
        easy = result.song.course("Easy")
        normal = result.song.course("Normal")
        if easy and normal:
            ov = overlap_at_ms(easy, normal)
            if ov["total"]:
                overlap_easy_normal.append(ov["rate"])

    summary = {
        "root": str(root),
        "total_files": len(successes) + len(failures),
        "success_count": len(successes),
        "failure_count": len(failures),
        "success_rate": round(100 * len(successes) / max(1, len(successes) + len(failures)), 2),
        "failures": failures[:50],
        "warning_buckets": dict(warn_counts.most_common(20)),
        "courses_parsed": dict(course_counts.most_common()),
        "easy_in_normal_time_overlap": {
            "count": len(overlap_easy_normal),
            "median": round(sorted(overlap_easy_normal)[len(overlap_easy_normal) // 2], 4)
            if overlap_easy_normal
            else None,
            "mean": round(sum(overlap_easy_normal) / len(overlap_easy_normal), 4)
            if overlap_easy_normal
            else None,
        },
    }
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys

    dataset = Path(__file__).resolve().parents[1] / "dataset" / "ESE"
    out = Path(__file__).resolve().parents[1] / "reports" / "parser_validation.json"
    summary = validate_dataset(dataset, report_path=out)
    print(
        f"parsed {summary['success_count']}/{summary['total_files']} "
        f"({summary['success_rate']}%) failures={summary['failure_count']}"
    )
    sys.exit(0 if summary["success_rate"] >= 95 else 1)
