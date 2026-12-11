"""Audio features for beat-aligned chart slots."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from preprocess.audio_feats import HOP, N_FFT, N_MELS, TARGET_SR

from .grid import offset_pad


def load_padded_audio(path: Path, offset_sec: float) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    pad = offset_pad(offset_sec)
    if pad > 0:
        y = np.concatenate([np.zeros(int(pad * sr), dtype=y.dtype), y])
    return y, sr


def compute_mel_and_onset(
    y: np.ndarray, sr: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0
    )
    mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP).astype(np.float32)
    times = librosa.frames_to_time(np.arange(mel_db.shape[1]), sr=sr, hop_length=HOP)
    return mel_db, times.astype(np.float32), oenv, times.astype(np.float32)


def _frame_at_time(times: np.ndarray, t: float) -> int:
    idx = int(np.searchsorted(times, t, side="left"))
    if idx >= len(times):
        return len(times) - 1
    if idx > 0 and abs(times[idx - 1] - t) < abs(times[idx] - t):
        return idx - 1
    return idx


def sample_at_time(
    mel: np.ndarray,
    mel_times: np.ndarray,
    oenv: np.ndarray,
    oenv_times: np.ndarray,
    t: float,
) -> tuple[np.ndarray, float]:
    fi = _frame_at_time(mel_times, t)
    oi = _frame_at_time(oenv_times, t)
    return mel[:, fi].astype(np.float32), float(oenv[oi])


def extract_chunk_mel(
    mel: np.ndarray,
    mel_times: np.ndarray,
    t0: float,
    t1: float,
) -> np.ndarray:
    """Mel frames in [t0, t1] padded/truncated to fixed length elsewhere."""
    mask = (mel_times >= t0) & (mel_times <= t1)
    if not np.any(mask):
        fi = _frame_at_time(mel_times, (t0 + t1) / 2.0)
        return mel[:, fi : fi + 1].T
    return mel[:, mask].T.astype(np.float32)
