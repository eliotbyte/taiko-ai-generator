"""Unit tests for MERT cache slicing (no GPU / transformers required)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_WS = Path(__file__).resolve().parents[2]
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.mert_cache import MERT_DIM, slice_mert_tape  # noqa: E402


def test_slice_mert_tape_basic() -> None:
    times = (np.arange(100, dtype=np.float32) / 75.0).astype(np.float32)
    tape = np.random.randn(100, MERT_DIM).astype(np.float16)
    latent, out_times, mask = slice_mert_tape(tape, times, 0.5, 1.0)
    assert latent.ndim == 2 and latent.shape[1] == MERT_DIM
    assert out_times[0] >= 0.5 - 1e-5
    assert out_times[-1] <= 1.0 + 1e-5
    assert mask.all()


def test_slice_mert_tape_pad() -> None:
    times = np.linspace(0, 1, 20, dtype=np.float32)
    tape = np.zeros((20, MERT_DIM), dtype=np.float16)
    latent, out_times, mask = slice_mert_tape(tape, times, 0.0, 1.0, max_frames=40)
    assert latent.shape == (40, MERT_DIM)
    assert mask.sum() == 20
    assert not mask[20:].any()
    assert (out_times[:20] == times).all()


def test_slice_mert_tape_truncate() -> None:
    times = np.linspace(0, 2, 80, dtype=np.float32)
    tape = np.zeros((80, MERT_DIM), dtype=np.float16)
    latent, out_times, mask = slice_mert_tape(tape, times, 0.0, 2.0, max_frames=40)
    assert latent.shape == (40, MERT_DIM)
    assert mask.all()
    assert (out_times == times[:40]).all()


if __name__ == "__main__":
    test_slice_mert_tape_basic()
    test_slice_mert_tape_pad()
    test_slice_mert_tape_truncate()
    print("ok")
