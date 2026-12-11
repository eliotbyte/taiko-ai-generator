"""Shared audio feature helpers for offset / beat preprocessing."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

TARGET_SR = 22050
N_FFT = 2048
HOP = 512
N_MELS = 80
MAX_SEC = 30.0


def rel_audio_path(rec: dict, root: Path) -> Path:
    return root / rec["audio_path"].replace("\\", "/")


def load_mono(path: Path, max_sec: float | None = MAX_SEC) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    if max_sec is not None:
        y = y[: int(max_sec * sr)]
    return y, sr


def log_mel(y: np.ndarray, sr: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def onset_envelope(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    times = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=HOP)
    return oenv.astype(np.float32), times.astype(np.float32)


def detect_beats_librosa(y: np.ndarray, sr: int) -> np.ndarray:
    _, frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP, units="frames")
    return librosa.frames_to_time(frames, sr=sr, hop_length=HOP).astype(np.float64)


def sample_oenv(oenv: np.ndarray, oenv_times: np.ndarray, t: float) -> float:
    if t <= oenv_times[0]:
        return float(oenv[0])
    if t >= oenv_times[-1]:
        return float(oenv[-1])
    return float(np.interp(t, oenv_times, oenv))
