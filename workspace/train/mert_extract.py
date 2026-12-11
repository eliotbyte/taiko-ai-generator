"""Frozen MERT-v1-95M forward + overlap/discard stitch."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .grid import offset_pad
from .mert_cache import (
    CHUNK_SEC,
    DISCARD_SEC,
    HOP_SEC,
    MERT_DIM,
    MERT_HZ,
    MERT_MODEL_ID,
    MERT_SR,
    require_mert_deps,
)

if TYPE_CHECKING:
    import torch


def load_padded_audio_mert(path: Path, offset_sec: float) -> tuple[np.ndarray, int]:
    """Mono 24 kHz with leading offset pad (same timeline as mel features)."""
    import librosa

    y, sr = librosa.load(path, sr=MERT_SR, mono=True)
    pad = offset_pad(offset_sec)
    if pad > 0:
        y = np.concatenate([np.zeros(int(pad * sr), dtype=y.dtype), y])
    return y, sr


def _load_mert_model(device: "torch.device"):
    require_mert_deps()
    from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

    config = AutoConfig.from_pretrained(MERT_MODEL_ID, trust_remote_code=True)
    if not hasattr(config, "conv_pos_batch_norm"):
        config.conv_pos_batch_norm = False
    model = AutoModel.from_pretrained(
        MERT_MODEL_ID, config=config, trust_remote_code=True
    )
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        MERT_MODEL_ID, trust_remote_code=True
    )
    model = model.to(device)
    model.eval()
    return model, processor


def _forward_window(
    model,
    processor,
    chunk: np.ndarray,
    sr: int,
    device: "torch.device",
) -> np.ndarray:
    import torch

    inputs = processor(chunk, sampling_rate=sr, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    # mean over 13 transformer layers -> [T, 768]
    hidden = torch.stack(outputs.hidden_states, dim=0).mean(dim=0).squeeze(0)
    return hidden.cpu().numpy().astype(np.float32)


def stitch_mert_tape(
    y: np.ndarray,
    sr: int,
    *,
    device: "torch.device | None" = None,
    model=None,
    processor=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Waveform (padded timeline) -> fp16 tape [T,768] + audio_times [T]."""
    require_mert_deps()
    import torch

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model is None or processor is None:
        model, processor = _load_mert_model(device)

    chunk_samples = int(round(CHUNK_SEC * sr))
    hop_samples = int(round(HOP_SEC * sr))
    discard_frames = int(round(DISCARD_SEC * MERT_HZ))

    latents: list[np.ndarray] = []
    times: list[np.ndarray] = []
    start = 0
    while start < len(y) or (start == 0 and len(y) == 0):
        end = start + chunk_samples
        chunk = y[start:end]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        frames = _forward_window(model, processor, chunk, sr, device)
        n = len(frames)
        lo = min(discard_frames, n)
        hi = max(lo, n - discard_frames)
        kept = frames[lo:hi]
        if len(kept):
            window_start = start / float(sr)
            frame_idx = np.arange(lo, hi, dtype=np.float32)
            t = window_start + frame_idx / MERT_HZ
            latents.append(kept)
            times.append(t.astype(np.float32))
        start += hop_samples
        if start >= len(y):
            break

    if not latents:
        empty = np.zeros((0, MERT_DIM), dtype=np.float16)
        return empty, np.zeros(0, dtype=np.float32)

    tape = np.concatenate(latents, axis=0).astype(np.float16)
    audio_times = np.concatenate(times, axis=0).astype(np.float32)
    return tape, audio_times
