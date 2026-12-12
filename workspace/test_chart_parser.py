#!/usr/bin/env python3
"""Spot checks for chart_parser."""

from pathlib import Path

from chart_parser import NoteType, overlap_at_ms, parse_file

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "ESE"


def test_wonderful_routine():
    path = DATASET / "09 Namco Original" / "wonderful ROUTINE" / "wonderful ROUTINE.tja"
    r = parse_file(path)
    assert r.ok, r.errors
    s = r.song
    assert s.metadata.bpm == 160
    assert s.metadata.offset_sec == -1.625
    assert len(s.courses) == 4
    oni = s.course("Oni")
    easy = s.course("Easy")
    assert oni and easy
    assert oni.note_count > easy.note_count
    # OFFSET:-1.625 → first measure starts 1.625 s into the audio
    assert oni.events[0].time_ms >= 1625.0 - 1e-6
    assert oni.events[0].note_type == NoteType.DON


def test_empty_course_ok():
    path = DATASET / "02 Anime" / "Together" / "Together.tja"
    r = parse_file(path)
    assert r.ok
    normal = r.song.course("Normal")
    assert normal is not None
    assert normal.note_count == 0


def test_overlap():
    path = DATASET / "05 Variety" / "INSPION" / "INSPION.tja"
    r = parse_file(path)
    assert r.ok
    ov = overlap_at_ms(r.song.course("Easy"), r.song.course("Normal"))
    assert ov["rate"] > 0.5


if __name__ == "__main__":
    test_wonderful_routine()
    test_empty_course_ok()
    test_overlap()
    print("all spot checks passed")
