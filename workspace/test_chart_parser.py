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


def _course_events(body: str, bpm: int = 120, offset: float = 0.0):
    from chart_parser import parse_string

    tja = f"TITLE:t\nBPM:{bpm}\nOFFSET:{offset}\n\nCOURSE:Oni\nLEVEL:1\n#START\n{body}\n#END\n"
    r = parse_string(tja)
    assert r.ok, r.errors
    return r.song.course("Oni").events


def _times(events):
    return [round(e.time_ms, 3) for e in events]


def test_offset_sign():
    # OFFSET:-1.5 → first measure at 1.5 s of audio
    assert _times(_course_events("1000,", offset=-1.5)) == [1500.0]


def test_mid_measure_bpmchange_applies_at_its_position():
    # 120 BPM: 4/4 measure = 2000 ms, 4 chars → 500 ms each.
    # After 2 chars switch to 60 BPM: remaining chars last 4000/4 = 1000 ms.
    ev = _course_events("11\n#BPMCHANGE 60\n11,\n1,")
    assert _times(ev) == [0.0, 500.0, 1000.0, 2000.0, 3000.0]


def test_mid_measure_delay_and_gogo():
    ev = _course_events("11\n#DELAY 0.25\n#GOGOSTART\n11,")
    assert _times(ev) == [0.0, 500.0, 1250.0, 1750.0]
    assert [e.gogo for e in ev] == [False, False, True, True]


def test_measure_mid_bar_takes_effect_next_measure():
    ev = _course_events("1\n#MEASURE 3/4\n1,1,")
    # first measure stays 4/4 (2000 ms, 2 chars); next is 3/4
    assert _times(ev) == [0.0, 1000.0, 2000.0]


def test_skipped_branch_commands_ignored_and_whitespace():
    body = "#BRANCHSTART p,0,0\n#N\n1 0 1 0,\n#E\n#BPMCHANGE 240\n1111,\n#M\n1111,\n#BRANCHEND\n1,"
    ev = _course_events(body)
    assert _times(ev) == [0.0, 1000.0, 2000.0]


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
