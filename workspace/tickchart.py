"""Lossless-ish chart representation on a measure-aware tick grid, and its TJA writer.

Grid: every course is walked measure by measure (chart_parser.Measure), each measure is cut
into 48 ticks per whole note × its #MEASURE signature (12 ticks per quarter beat). That holds
16ths, 8th/16th triplets and 24ths exactly; ~0.1% of notes (5- or 7-char measures, 32nds)
are snapped to the nearest tick and counted in `offgrid`.

Tick times come from the parser's own char times, so mid-measure #BPMCHANGE / #DELAY,
#MEASURE and per-course BPM timelines are respected. Every tick also carries BPM, GOGO
and SCROLL, and its position in the bar (beat index, position inside the beat).

Classes: see CLASSES. Rolls/balloons are a start class plus an END tick, as in TJA.

`to_tja()` writes a TickChart back; `roundtrip_errors()` re-parses it and compares
with the original events — the gate that this format does not lose information.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from chart_parser import (
    Measure,
    NotationParser,
    build_song_metadata,
    extract_notation,
    normalize_course_name,
    parse_metadata_block,
    parse_string,
    read_tja_text,
)

TICKS_PER_WHOLE = 48
TICKS_PER_BEAT = TICKS_PER_WHOLE // 4  # 12

CLASSES: tuple[str, ...] = (
    "REST",
    "DON",
    "KA",
    "DON_BIG",
    "KA_BIG",
    "ROLL",
    "ROLL_BIG",
    "BALLOON",
    "BALLOON_BIG",
    "END",
)
C = {name: i for i, name in enumerate(CLASSES)}
# TJA chars → class. A/B (2-player big notes) read as big notes; F (hidden) is dropped.
CHAR_TO_CLASS = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "9": 8, "8": 9, "A": 3, "B": 4}
CLASS_TO_CHAR = {1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "9", 9: "8"}
HIT_CLASSES = frozenset({1, 2, 3, 4})
SPAN_CLASSES = frozenset({5, 6, 7, 8})


@dataclass
class TickChart:
    course: str
    offset_sec: float
    times_ms: np.ndarray  # [N] float64, audio timeline
    labels: np.ndarray  # [N] int8, CLASSES
    measure: np.ndarray  # [N] int32 measure index
    tick: np.ndarray  # [N] int16 tick inside the measure
    bpm: np.ndarray  # [N] float32
    gogo: np.ndarray  # [N] int8
    scroll: np.ndarray  # [N] float32
    measures: list[tuple[int, int, float, float, int]]  # (num, den, start_ms, end_ms, n_ticks)
    level: int | None = None
    balloon: list[int] = field(default_factory=list)
    n_notes: int = 0
    offgrid: int = 0  # notes snapped to a neighbouring tick
    lost: int = 0  # notes that collided with another note after snapping

    @property
    def beat(self) -> np.ndarray:
        """Quarter-beat index inside the bar."""
        return (self.tick // TICKS_PER_BEAT).astype(np.int8)

    @property
    def pos_in_beat(self) -> np.ndarray:
        """0..11; 0 = on the beat, 6 = 8th, 3/9 = 16ths, 4/8 = triplets."""
        return (self.tick % TICKS_PER_BEAT).astype(np.int8)


def _ticks_in(m: Measure) -> int:
    return max(1, round(TICKS_PER_WHOLE * m.num / m.den))


def from_measures(
    measures: list[Measure],
    *,
    course: str,
    offset_sec: float,
    level: int | None = None,
    balloon: list[int] | None = None,
) -> TickChart:
    times, labels, m_idx, ticks, bpm, gogo, scroll = [], [], [], [], [], [], []
    meas_info = []
    n_notes = offgrid = lost = 0
    last_bpm, last_gogo, last_scroll = (measures[0].bpm_start if measures else 120.0), False, 1.0
    for mi, m in enumerate(measures):
        t_n = _ticks_in(m)
        n = len(m.chars)
        k = np.arange(t_n)
        if n:
            xs = np.arange(n + 1, dtype=np.float64)
            ts = np.array([*m.char_times_ms, m.end_ms], dtype=np.float64)
            x = k * n / t_n
            times.append(np.interp(x, xs, ts))
            ci = np.minimum(np.floor(x + 1e-9).astype(int), n - 1)
            bpm.append(np.asarray(m.char_bpm, dtype=np.float32)[ci])
            gogo.append(np.asarray(m.char_gogo, dtype=np.int8)[ci])
            scroll.append(np.asarray(m.char_scroll, dtype=np.float32)[ci])
            last_bpm, last_gogo, last_scroll = m.char_bpm[-1], m.char_gogo[-1], m.char_scroll[-1]
        else:
            times.append(m.start_ms + (m.end_ms - m.start_ms) * k / t_n)
            bpm.append(np.full(t_n, m.bpm_start if m.bpm_start else last_bpm, dtype=np.float32))
            gogo.append(np.full(t_n, last_gogo, dtype=np.int8))
            scroll.append(np.full(t_n, last_scroll, dtype=np.float32))
        lab = np.zeros(t_n, dtype=np.int8)
        for i, ch in enumerate(m.chars):
            cls = CHAR_TO_CLASS.get(ch)
            if cls is None:
                continue
            n_notes += 1
            pos = Fraction(i * t_n, n)
            tk = int(pos) if pos.denominator == 1 else min(t_n - 1, round(float(pos)))
            if pos.denominator != 1:
                offgrid += 1
            if lab[tk] != 0:
                lost += 1
                continue
            lab[tk] = cls
        labels.append(lab)
        m_idx.append(np.full(t_n, mi, dtype=np.int32))
        ticks.append(k.astype(np.int16))
        meas_info.append((m.num, m.den, float(m.start_ms), float(m.end_ms), t_n))

    def cat(xs, dt):
        return np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt)

    return TickChart(
        course=course,
        offset_sec=offset_sec,
        times_ms=cat(times, np.float64),
        labels=cat(labels, np.int8),
        measure=cat(m_idx, np.int32),
        tick=cat(ticks, np.int16),
        bpm=cat(bpm, np.float32),
        gogo=cat(gogo, np.int8),
        scroll=cat(scroll, np.float32),
        measures=meas_info,
        level=level,
        balloon=list(balloon or []),
        n_notes=n_notes,
        offgrid=offgrid,
        lost=lost,
    )


def parse_courses(tja_path: Path | str) -> dict[str, TickChart]:
    """All standard courses of a TJA (default branch), Edit (Ura) included, each on its own measure grid."""
    text = read_tja_text(Path(tja_path))
    parts = re.split(r"(?m)^COURSE\s*:", text)
    meta = build_song_metadata(parse_metadata_block(parts[0]))
    out: dict[str, TickChart] = {}
    for part in parts[1:]:
        lines = part.splitlines()
        if not lines:
            continue
        name = normalize_course_name(lines[0].strip())
        if name not in ("Easy", "Normal", "Hard", "Oni", "Edit") or name in out:
            continue
        body = "\n".join(lines[1:])
        notation = extract_notation(body)
        if not notation:
            continue
        cmeta = parse_metadata_block(body[:2000])
        level = None
        try:
            level = int(cmeta.get("LEVEL", "").split(",")[0])
        except ValueError:
            pass
        balloon = [int(x) for x in re.findall(r"\d+", cmeta.get("BALLOON", ""))]
        p = NotationParser(meta.bpm, meta.offset_sec)
        p.parse(notation)
        out[name] = from_measures(p.measures, course=name, offset_sec=meta.offset_sec, level=level, balloon=balloon)
    return out


# ---------------------------------------------------------------- writer


def _fmt(x: float) -> str:
    return f"{x:.6f}".rstrip("0").rstrip(".")


def to_tja(tc: TickChart, *, title: str = "generated", wave: str = "song.ogg") -> str:
    """Write a TickChart as a TJA course. Measures keep their signature; each measure is
    written at the coarsest resolution that keeps every note and every BPM/GOGO/SCROLL change."""
    if not tc.measures:
        raise ValueError("empty chart")
    lines = [
        f"TITLE:{title}",
        f"BPM:{_fmt(float(tc.bpm[0]))}",
        f"WAVE:{wave}",
        f"OFFSET:{_fmt(tc.offset_sec)}",
        "",
        f"COURSE:{tc.course}",
        f"LEVEL:{tc.level or 1}",
        f"BALLOON:{','.join(map(str, tc.balloon))}",
        "#START",
    ]
    cur_sig = (4, 4)
    cur_bpm, cur_gogo, cur_scroll = float(tc.bpm[0]), 0, 1.0
    prev_end: float | None = None
    pos = 0
    for num, den, start_ms, end_ms, t_n in tc.measures:
        sl = slice(pos, pos + t_n)
        pos += t_n
        lab, bpm, gogo, scroll = tc.labels[sl], tc.bpm[sl], tc.gogo[sl], tc.scroll[sl]
        if (num, den) != cur_sig:
            lines.append(f"#MEASURE {num}/{den}")
            cur_sig = (num, den)
        if prev_end is not None and abs(start_ms - prev_end) > 0.01:
            lines.append(f"#DELAY {_fmt((start_ms - prev_end) / 1000.0)}")
        prev_end = end_ms
        # resolution: gcd of measure length and every tick where something happens
        marks = [t_n] + [int(i) for i in np.flatnonzero(lab)]
        st_b, st_g, st_s = cur_bpm, cur_gogo, cur_scroll
        for i in range(t_n):
            if bpm[i] != st_b or gogo[i] != st_g or scroll[i] != st_s:
                marks.append(i)
                st_b, st_g, st_s = bpm[i], gogo[i], scroll[i]
        step = math.gcd(*marks)
        row: list[str] = []
        for i in range(0, t_n, step):
            cmds = []
            if bpm[i] != cur_bpm:
                cmds.append(f"#BPMCHANGE {_fmt(float(bpm[i]))}")
                cur_bpm = float(bpm[i])
            if gogo[i] != cur_gogo:
                cmds.append("#GOGOSTART" if gogo[i] else "#GOGOEND")
                cur_gogo = int(gogo[i])
            if scroll[i] != cur_scroll:
                cmds.append(f"#SCROLL {_fmt(float(scroll[i]))}")
                cur_scroll = float(scroll[i])
            if cmds:
                if row:
                    lines.append("".join(row))
                    row = []
                lines.extend(cmds)
            row.append(CLASS_TO_CHAR.get(int(lab[i]), "0"))
        lines.append("".join(row) + ",")
    lines.append("#END")
    return "\n".join(lines) + "\n"


def events_of(tc: TickChart) -> list[tuple[float, int, int, float]]:
    """(time_ms, class, gogo, scroll) for every non-rest tick."""
    idx = np.flatnonzero(tc.labels)
    return [(float(tc.times_ms[i]), int(tc.labels[i]), int(tc.gogo[i]), float(tc.scroll[i])) for i in idx]


def roundtrip_errors(tc: TickChart, *, tol_ms: float = 1.0) -> list[str]:
    """Write → re-parse → compare note events. Empty list = identical."""
    text = to_tja(tc)
    r = parse_string(text)
    if not r.ok or r.song.course(tc.course) is None:
        return [f"reparse failed: {r.errors}"]
    p = NotationParser(r.song.metadata.bpm, r.song.metadata.offset_sec)
    body = re.split(r"(?m)^COURSE\s*:", text)[1]
    p.parse(extract_notation("\n".join(body.splitlines()[1:])))
    back = from_measures(p.measures, course=tc.course, offset_sec=tc.offset_sec)
    a, b = events_of(tc), events_of(back)
    errs = []
    if len(a) != len(b):
        errs.append(f"note count {len(a)} → {len(b)}")
    for (ta, ca, ga, sa), (tb, cb, gb, sb) in zip(a, b):
        if abs(ta - tb) > tol_ms or ca != cb or ga != gb or abs(sa - sb) > 1e-4:
            errs.append(f"t={ta:.1f}ms cls={CLASSES[ca]} gogo={ga} scroll={sa} → t={tb:.1f}ms cls={CLASSES[cb]} gogo={gb} scroll={sb}")
            if len(errs) > 5:
                break
    return errs
