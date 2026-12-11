"""Grid slots → multi-COURSE `.tja` file."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from train.constants import NOTE_TO_IDX, SCROLL_BUCKETS, STAGES
from train.grid import GridSlot

IDX_TO_CHAR: dict[int, str] = {
    0: "0",
    1: "1",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "A",
    11: "B",
    12: "F",
}

SLOTS_PER_MEASURE = 16  # 4/4 @ 16th notes

# Model often spams roll/balloon classes; map to playable don/ka for export.
_EXPORT_NOTE_IDX: dict[int, int] = {
    NOTE_TO_IDX["ROLL_START"]: NOTE_TO_IDX["DON"],
    NOTE_TO_IDX["ROLL_BIG_START"]: NOTE_TO_IDX["DON_BIG"],
    NOTE_TO_IDX["BALLOON_START"]: NOTE_TO_IDX["DON"],
    NOTE_TO_IDX["BALLOON_BIG_START"]: NOTE_TO_IDX["DON_BIG"],
    NOTE_TO_IDX["ROLL_END"]: NOTE_TO_IDX["REST"],
    NOTE_TO_IDX["HIDDEN"]: NOTE_TO_IDX["REST"],
}


def collapse_slots_for_export(slots: list[GridSlot]) -> list[GridSlot]:
    """Roll/balloon logits → don/ka so exported charts are listenable."""
    out: list[GridSlot] = []
    for slot in slots:
        idx = _EXPORT_NOTE_IDX.get(slot.note_idx, slot.note_idx)
        out.append(slot if idx == slot.note_idx else replace(slot, note_idx=idx))
    return out


def _slot_char(slot: GridSlot) -> str:
    return IDX_TO_CHAR.get(slot.note_idx, "0")


def _course_notation(
    slots: list[GridSlot],
    segments: list | None = None,
) -> list[str]:
    """Build notation lines with #GOGOSTART/#SCROLL/#BPMCHANGE commands."""
    lines: list[str] = []
    gogo = False
    scroll = 1.0
    measure_chars: list[str] = []
    seg_idx = 0

    def flush_measure() -> None:
        nonlocal measure_chars
        if measure_chars:
            lines.append("".join(measure_chars) + ",")
            measure_chars = []

    for slot in slots:
        if segments and len(segments) > 1:
            while (
                seg_idx + 1 < len(segments)
                and slot.chart_time >= segments[seg_idx + 1].start_sec - 1e-6
            ):
                flush_measure()
                seg_idx += 1
                lines.append(f"#BPMCHANGE {segments[seg_idx].bpm:g}")

        if slot.gogo and not gogo:
            flush_measure()
            lines.append("#GOGOSTART")
            gogo = True
        elif not slot.gogo and gogo:
            flush_measure()
            lines.append("#GOGOEND")
            gogo = False

        scroll_val = SCROLL_BUCKETS[slot.scroll_bucket]
        if abs(scroll_val - scroll) > 0.01:
            flush_measure()
            lines.append(f"#SCROLL {scroll_val:g}")
            scroll = scroll_val

        measure_chars.append(_slot_char(slot))
        if len(measure_chars) >= SLOTS_PER_MEASURE:
            flush_measure()

    flush_measure()
    if gogo:
        lines.append("#GOGOEND")
    return lines


def export_tja(
    path: Path,
    *,
    title: str,
    wave_name: str,
    offset_sec: float,
    bpm: float,
    stage_slots: dict[str, list[GridSlot]],
    bpm_segments: list | None = None,
    subtitle: str = "",
) -> None:
    """Write a minimal `.tja` with Easy→Oni courses."""
    path.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "//TJADB Project",
        f"TITLE:{title}",
        f"WAVE:{wave_name}",
        f"OFFSET:{offset_sec:g}",
        f"BPM:{bpm:g}",
        "",
    ]
    if subtitle:
        header.insert(2, f"SUBTITLE:{subtitle}")

    body: list[str] = []
    for stage in STAGES:
        slots = stage_slots.get(stage)
        if not slots:
            continue
        slots = collapse_slots_for_export(slots)
        body.extend(
            [
                f"COURSE:{stage}",
                "LEVEL:5",
                "BALLOON:",
                "",
                "#START",
            ]
        )
        body.extend(_course_notation(slots, bpm_segments))
        body.extend(["#END", ""])

    path.write_text("\n".join(header + body), encoding="utf-8", errors="replace")
