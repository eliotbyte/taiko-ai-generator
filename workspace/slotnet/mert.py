"""MERT-v1-95M (m-a-p, HuggingFace) as a frozen audio encoder: 24 kHz in, 75 Hz frames out,
13 hidden states x 768. Weights live in HF_HOME (workspace/cache/hf), pinned revision."""

from __future__ import annotations

import numpy as np
import torch

MERT_ID = "m-a-p/MERT-v1-95M"
MERT_REV = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
MERT_SR = 24000
MERT_FPS = 75.0
N_LAYERS = 13
DIM = 768


def load_mert(device: str = "cuda"):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MERT_ID, revision=MERT_REV, trust_remote_code=True)
    return model.to(device).eval().half()


@torch.no_grad()
def mert_hidden(model, y: np.ndarray, sr: int, layers: list[int] | None = None, chunk_s: float = 30.0,
                margin_s: float = 5.0, device: str = "cuda") -> np.ndarray:
    """Hidden states for mono audio y at rate sr -> [T75, len(layers), 768] float16.
    Long audio goes in chunk_s windows with margin_s of context each side (the margins are cut)."""
    import torchaudio.functional as AF

    layers = list(range(N_LAYERS)) if layers is None else layers
    x = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    if sr != MERT_SR:
        x = AF.resample(x, sr, MERT_SR)
    x = (x - x.mean()) / (x.std() + 1e-7)  # Wav2Vec2FeatureExtractor do_normalize
    n_out = int(np.ceil(len(x) / MERT_SR * MERT_FPS))
    out = np.zeros((n_out, len(layers), DIM), dtype=np.float16)
    step = int(chunk_s * MERT_SR)
    marg = int(margin_s * MERT_SR)
    for s in range(0, len(x), step):
        a, b = max(0, s - marg), min(len(x), s + step + marg)
        seg = x[a:b]
        if len(seg) < 400 * 2:  # too short for the conv stack
            continue
        hs = model(seg[None].to(device).half(), output_hidden_states=True).hidden_states
        h = torch.stack([hs[i][0] for i in layers], 1).float().cpu().numpy()  # [t, L, 768]
        f0 = int(round((s - a) / MERT_SR * MERT_FPS))
        o0 = int(round(s / MERT_SR * MERT_FPS))
        n = min(int(round(step / MERT_SR * MERT_FPS)), n_out - o0, len(h) - f0)
        if n > 0:
            out[o0:o0 + n] = h[f0:f0 + n]
    return out
