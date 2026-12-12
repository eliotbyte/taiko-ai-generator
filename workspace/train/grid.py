"""Quarter-beat grid labels from unified events + GT BPM timeline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from chart_parser import (
    BpmSegment,
    NOTE_CHARS,
    NotationParser,
    NoteType,
    bpm_timeline_from_file,
    build_song_metadata,
    extract_notation,
    ms_per_measure,
    normalize_course_name,
    parse_metadata_block,
    read_tja_text,
)

from .constants import (
    BEATS_PER_CHUNK,
    NOTE_TO_IDX,
    SCROLL_BUCKETS,
    SLOTS_PER_CHUNK,
    SUBDIV_PER_BEAT,
)

SlotLabel = tuple[int, int, int]  # note_idx, gogo, scroll_bucket


@dataclass(frozen=True)
class GridSlot:
    chart_time: float
    padded_time: float
    note_idx: int
    gogo: int
    scroll_bucket: int


@dataclass(frozen=True)
class ChartChunk:
    chunk_idx: int
    beat_start: int
    beat_end: int
    chart_t_start: float
    chart_t_end: float
    padded_t_start: float
    padded_t_end: float
    position_frac: float
    slots: tuple[GridSlot, ...]


def offset_pad(offset_sec: float) -> float:
    """Silence to prepend to audio so notes before audio start (OFFSET > 0) stay at t >= 0.

    Chart times are on the audio timeline (first measure at -OFFSET), so a negative OFFSET
    needs no padding.
    """
    return max(0.0, offset_sec)


def to_padded(chart_time: float, offset_sec: float) -> float:
    return chart_time + offset_pad(offset_sec)


def segment_end(segments: list[BpmSegment], idx: int, song_end_sec: float) -> float:
    if idx + 1 < len(segments):
        return segments[idx + 1].start_sec
    return song_end_sec


def synth_chart_beats(
    segments: list[BpmSegment],
    end_sec: float,
    *,
    subdiv: int = SUBDIV_PER_BEAT,
) -> list[float]:
    """Beat-aligned slots: `subdiv` slots per beat (16th notes in 4/4)."""
    beats: list[float] = []
    for i, seg in enumerate(segments):
        t_end = segment_end(segments, i, end_sec)
        beat_period = 60.0 / seg.bpm
        slot_period = beat_period / subdiv
        t = seg.start_sec
        while t < t_end - 1e-9:
            beats.append(t)
            t += slot_period
    return beats


def scroll_to_bucket(scroll: float) -> int:
    best = 0
    best_dist = abs(SCROLL_BUCKETS[0] - scroll)
    for i, val in enumerate(SCROLL_BUCKETS):
        dist = abs(val - scroll)
        if dist < best_dist:
            best_dist = dist
            best = i
    return best


def _state_at_time(events: list[dict], t: float) -> tuple[bool, float]:
    gogo = False
    scroll = 1.0
    for ev in events:
        if ev["time"] <= t + 1e-9:
            gogo = bool(ev["gogo"])
            scroll = float(ev["scroll"])
        else:
            break
    return gogo, scroll


def note_type_to_label_idx(nt: NoteType) -> int:
    if nt == NoteType.REST:
        return NOTE_TO_IDX["REST"]
    return NOTE_TO_IDX.get(nt.value.upper(), NOTE_TO_IDX["HIDDEN"])


class NativeSlotParser(NotationParser):
    """Walk `.tja` notation and emit one label per chart character (incl. REST)."""

    def __init__(self, initial_bpm: float, offset_sec: float, branch: str = "N"):
        super().__init__(initial_bpm, offset_sec, branch)
        self.slots: list[GridSlot] = []

    def _flush_measure(self) -> None:
        segs = self.state.measure_segments
        self.state.measure_segments = []
        bar_len = sum(len(s) for s in segs)
        ms_meas = ms_per_measure(
            self.state.bpm, self.state.measure_num, self.state.measure_den
        )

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
                    self.state.chart_ms += inc
                    continue
                if self.state.delay_pending:
                    self.state.chart_ms += self.state.delay_pending
                    self.state.delay_pending = 0.0

                ntype = NoteType.from_char(ch)
                chart_t = (self.offset_ms + self.state.chart_ms) / 1000.0
                self.slots.append(
                    GridSlot(
                        chart_time=chart_t,
                        padded_time=to_padded(chart_t, self.offset_sec),
                        note_idx=note_type_to_label_idx(ntype),
                        gogo=int(self.state.gogo),
                        scroll_bucket=scroll_to_bucket(self.state.scroll),
                    )
                )
                self.state.chart_ms += inc


def _course_notation(tja_path: Path, course: str) -> tuple[float, float, str]:
    text = read_tja_text(tja_path)
    parts = re.split(r"(?m)^COURSE\s*:", text)
    meta = build_song_metadata(parse_metadata_block(parts[0]))
    if meta.bpm is None or meta.bpm <= 0:
        raise ValueError(f"no BPM in {tja_path}")
    for part in parts[1:]:
        lines = part.splitlines()
        if not lines:
            continue
        name = normalize_course_name(lines[0].strip())
        if name != course:
            continue
        notation = extract_notation("\n".join(lines[1:]))
        if notation:
            return float(meta.bpm), float(meta.offset_sec), notation
    raise ValueError(f"course {course!r} not found in {tja_path}")


def build_native_grid(tja_path: Path | str, *, course: str = "Easy") -> list[GridSlot]:
    """Chart-native slot grid from `.tja` notation walk (M1 default)."""
    path = Path(tja_path)
    bpm, offset_sec, notation = _course_notation(path, course)
    parser = NativeSlotParser(bpm, offset_sec)
    parser.parse(notation)
    return parser.slots


SUSTAINED_NOTE_IDX = frozenset(
    {
        NOTE_TO_IDX["ROLL_START"],
        NOTE_TO_IDX["ROLL_BIG_START"],
        NOTE_TO_IDX["BALLOON_START"],
        NOTE_TO_IDX["BALLOON_BIG_START"],
    }
)


def expand_sustained_notes(slots: list[GridSlot]) -> list[GridSlot]:
    """Label REST continuation slots inside roll/balloon spans (chart semantics)."""
    if not slots:
        return slots
    out: list[GridSlot] = []
    active_idx: int | None = None
    for slot in slots:
        if slot.note_idx in SUSTAINED_NOTE_IDX:
            active_idx = slot.note_idx
            out.append(slot)
            continue
        if slot.note_idx == NOTE_TO_IDX["ROLL_END"]:
            active_idx = None
            out.append(slot)
            continue
        if active_idx is not None and slot.note_idx == NOTE_TO_IDX["REST"]:
            out.append(
                GridSlot(
                    chart_time=slot.chart_time,
                    padded_time=slot.padded_time,
                    note_idx=active_idx,
                    gogo=slot.gogo,
                    scroll_bucket=slot.scroll_bucket,
                )
            )
        else:
            if slot.note_idx != NOTE_TO_IDX["REST"]:
                active_idx = None
            out.append(slot)
    return out


def build_snap_grid(
    events: list[dict],
    segments: list[BpmSegment],
    *,
    offset_sec: float,
    duration_sec: float,
    snap_tol_ratio: float = 0.45,
) -> list[GridSlot]:
    """Snap sparse unified events onto beat grid; fill REST + carried gogo/scroll."""
    beats = synth_chart_beats(segments, duration_sec)
    if not beats:
        return []

    sorted_events = sorted(events, key=lambda e: e["time"])
    bpm0 = segments[0].bpm if segments else 120.0
    slot_period = (60.0 / bpm0) / SUBDIV_PER_BEAT
    tol = snap_tol_ratio * slot_period

    used_events: set[int] = set()
    slots: list[GridSlot] = []

    for bt in beats:
        gogo, scroll = _state_at_time(sorted_events, bt)
        note_idx = NOTE_TO_IDX["REST"]
        best_dist = tol + 1.0
        best_j = -1
        for j, ev in enumerate(sorted_events):
            if j in used_events:
                continue
            dist = abs(ev["time"] - bt)
            if dist <= tol and dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j >= 0:
            ev = sorted_events[best_j]
            ntype = ev["type"]
            note_idx = NOTE_TO_IDX.get(ntype, NOTE_TO_IDX["HIDDEN"])
            gogo = int(bool(ev["gogo"]))
            scroll = float(ev["scroll"])
            used_events.add(best_j)
        slots.append(
            GridSlot(
                chart_time=bt,
                padded_time=to_padded(bt, offset_sec),
                note_idx=note_idx,
                gogo=gogo,
                scroll_bucket=scroll_to_bucket(scroll),
            )
        )
    return expand_sustained_notes(slots)


def iter_chunks(
    slots: list[GridSlot],
    *,
    duration_sec: float,
    slots_per_chunk: int = SLOTS_PER_CHUNK,
    stride_slots: int | None = None,
) -> list[ChartChunk]:
    """8-beat windows; optional stride for overlap (v0.3 inference stitch)."""
    from .constants import CHUNK_STRIDE_BEATS, SUBDIV_PER_BEAT as _spb

    if stride_slots is None:
        stride_slots = slots_per_chunk
    chunks: list[ChartChunk] = []
    n_slots = len(slots)
    chunk_i = 0
    s = 0
    while s + slots_per_chunk <= n_slots:
        e = s + slots_per_chunk
        chunk_slots = tuple(slots[s:e])
        mid = (chunk_slots[0].chart_time + chunk_slots[-1].chart_time) / 2.0
        chunks.append(
            ChartChunk(
                chunk_idx=chunk_i,
                beat_start=s // _spb,
                beat_end=e // _spb,
                chart_t_start=chunk_slots[0].chart_time,
                chart_t_end=chunk_slots[-1].chart_time,
                padded_t_start=chunk_slots[0].padded_time,
                padded_t_end=chunk_slots[-1].padded_time,
                position_frac=mid / max(duration_sec, 1e-6),
                slots=chunk_slots,
            )
        )
        chunk_i += 1
        s += stride_slots
    return chunks


def stitch_overlap_predictions(
    chunk_preds: list[list[int]],
    *,
    slots_per_chunk: int = SLOTS_PER_CHUNK,
    overlap_slots: int | None = None,
) -> list[int]:
    """Merge strided chunk preds.

    Default overlap_slots=0 matches ``iter_chunks`` (stride=full chunk).
    Pass OVERLAP_SLOTS only if chunks were built with 50% stride — otherwise
    stitch drops the first half of every chunk after the first and you get
    the classic 16-on / 16-off holes in golden strips.
    """
    if overlap_slots is None:
        overlap_slots = 0
    if not chunk_preds:
        return []
    if len(chunk_preds) == 1:
        return list(chunk_preds[0])
    if overlap_slots <= 0:
        out: list[int] = []
        for preds in chunk_preds:
            out.extend(preds)
        return out
    out = list(chunk_preds[0])
    for preds in chunk_preds[1:]:
        out.extend(preds[overlap_slots:])
    return out


def load_bpm_timeline(tja_path: Path | str) -> list[BpmSegment]:
    return bpm_timeline_from_file(tja_path)
