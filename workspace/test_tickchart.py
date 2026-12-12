"""tickchart: measure-aware 48-tick grid and its TJA round trip."""

import re

import numpy as np

from chart_parser import NotationParser, extract_notation
from tickchart import C, from_measures, roundtrip_errors, to_tja


def _chart(body: str, bpm: float = 120.0, offset: float = 0.0):
    p = NotationParser(bpm, offset)
    p.parse(body)
    return from_measures(p.measures, course="Oni", offset_sec=offset)


def test_ticks_per_measure_follow_signature():
    tc = _chart("1,\n#MEASURE 3/4\n1,\n#MEASURE 7/8\n1,")
    assert [m[4] for m in tc.measures] == [48, 36, 42]
    assert len(tc.labels) == 48 + 36 + 42


def test_triplets_and_16ths_are_exact():
    # 12 chars per 4/4 measure = 8th triplets; 16 chars = 16ths
    tc = _chart("111111111111,\n1111111111111111,")
    assert tc.offgrid == 0 and tc.lost == 0
    ev = np.flatnonzero(tc.labels)
    assert list(ev[:12]) == list(range(0, 48, 4))
    assert list(ev[12:]) == list(range(48, 96, 3))


def test_beat_and_pos_in_beat():
    tc = _chart("1010,")
    assert list(tc.beat[[0, 12, 24, 36]]) == [0, 1, 2, 3]
    assert list(tc.pos_in_beat[[0, 6, 3]]) == [0, 6, 3]


def test_times_and_classes_match_parser():
    tc = _chart("1234,\n5008,\n7008,", bpm=120.0, offset=-1.0)
    ev = np.flatnonzero(tc.labels)
    assert [int(tc.labels[i]) for i in ev] == [C["DON"], C["KA"], C["DON_BIG"], C["KA_BIG"], C["ROLL"], C["END"], C["BALLOON"], C["END"]]
    assert np.allclose(tc.times_ms[ev[:4]], [1000, 1500, 2000, 2500])


def test_mid_measure_bpm_change_ticks():
    tc = _chart("11\n#BPMCHANGE 60\n11,")
    ev = np.flatnonzero(tc.labels)
    assert np.allclose(tc.times_ms[ev], [0, 500, 1000, 2000])
    assert tc.bpm[ev[1]] == 120 and tc.bpm[ev[2]] == 60


def test_roundtrip_with_commands():
    body = "1011,\n#GOGOSTART\n11\n#BPMCHANGE 150\n#SCROLL 1.5\n22,\n#GOGOEND\n#MEASURE 3/4\n500008,\n#DELAY 0.1\n1,\n,\n111111111111,"
    tc = _chart(body, offset=-2.0)
    assert roundtrip_errors(tc) == []
    text = to_tja(tc)
    assert "#BPMCHANGE 150" in text and "#MEASURE 3/4" in text and "#DELAY 0.1" in text
    assert re.search(r"(?m)^#START", text) and extract_notation(text.split("COURSE:")[1])
