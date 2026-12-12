"""Data gate: chart notes must sit on audio onsets (see check_alignment.py)."""

import random

import pytest

from check_alignment import MIN_GOOD_FRAC, UNIFIED, Z_GOOD, load_records, run

pytestmark = pytest.mark.skipif(not UNIFIED.is_file(), reason="unified.jsonl not built")


def test_notes_align_with_onsets():
    recs = random.Random(123).sample(load_records(), 40)
    res = run(recs)
    assert res["n"] >= 30
    assert res["good_frac"] >= MIN_GOOD_FRAC, (
        f"only {res['good_frac']:.0%} songs have onset z >= {Z_GOOD} "
        f"(mean z={res['z_mean']:.2f}); worst: {res['bad'][:5]}"
    )
