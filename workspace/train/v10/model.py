"""DETR-style slot decoder: cross-attn (slots ← audio) + self-attn + FFN."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import N_NOTE_CLASSES, N_V01_CLASSES, SLOTS_PER_CHUNK
from ..v04_labels import N_V04_CLASSES
from .config import ExperimentConfig
from .slot_encoder import SlotFeatureEncoder


def _n_classes(class_set: str) -> int:
    if class_set == "v01":
        return N_V01_CLASSES
    if class_set == "v04":
        return N_V04_CLASSES
    return N_NOTE_CLASSES


class _DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        use_cross: bool,
        time_bias: bool,
    ) -> None:
        super().__init__()
        self.use_cross = use_cross
        self.time_bias = time_bias
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = (
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            if use_cross
            else None
        )
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.n1 = nn.LayerNorm(d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.n3 = nn.LayerNorm(d_model)

    def _time_bias(
        self,
        chart_time: torch.Tensor,
        audio_times: torch.Tensor,
        lam: float,
    ) -> torch.Tensor:
        # [B, S, T]
        return -lam * (chart_time.unsqueeze(-1) - audio_times.unsqueeze(1)).abs()

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        mem_mask: torch.Tensor | None,
        *,
        chart_time: torch.Tensor | None = None,
        audio_times: torch.Tensor | None = None,
        time_bias_lambda: float = 10.0,
    ) -> torch.Tensor:
        h, _ = self.self_attn(self.n1(x), self.n1(x), self.n1(x))
        x = x + h
        if self.cross_attn is not None:
            q = self.n2(x)
            k = v = mem
            if self.time_bias and chart_time is not None and audio_times is not None:
                bias = self._time_bias(chart_time, audio_times, time_bias_lambda)
                # manual attn for bias (MHA doesn't expose additive mask per pair easily)
                d_h = q.shape[-1] // self.cross_attn.num_heads
                scale = 1.0 / math.sqrt(d_h)
                attn = torch.matmul(q, k.transpose(-2, -1)) * scale + bias
                if mem_mask is not None:
                    attn = attn.masked_fill(mem_mask.unsqueeze(1), float("-inf"))
                w = F.softmax(attn, dim=-1)
                ctx = torch.matmul(w, v)
                x = x + ctx
            else:
                h2, _ = self.cross_attn(
                    q, k, v, key_padding_mask=mem_mask, need_weights=False
                )
                x = x + h2
        x = x + self.ff(self.n3(x))
        return x


class MelAudioTower(nn.Module):
    """Chunk mel [B, T, n_mels] → memory [B, T, d_model]."""

    def __init__(self, n_mels: int, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(n_mels, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.proj(mel)


class MertAudioTower(nn.Module):
    """Cached MERT tape slice [B, T, 768] → memory [B, T, d_model]."""

    def __init__(self, d_mert: int, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_mert, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, audio_latent: torch.Tensor) -> torch.Tensor:
        return self.proj(audio_latent)


class TaikoSlotModelV10(nn.Module):
    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.audio_tower == "mel":
            self.audio = MelAudioTower(cfg.n_mels, cfg.d_model)
        elif cfg.audio_tower == "mert":
            self.audio = MertAudioTower(cfg.mert_dim, cfg.d_model)
        else:
            raise ValueError(f"unknown audio_tower: {cfg.audio_tower!r}")
        self.slot_enc = SlotFeatureEncoder(cfg.d_model)
        self.layers = nn.ModuleList(
            [
                _DecoderLayer(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.dropout,
                    use_cross=(i < cfg.n_cross_layers),
                    time_bias=cfg.time_bias,
                )
                for i in range(cfg.n_decoder_layers)
            ]
        )
        self.head = nn.Linear(cfg.d_model, _n_classes(cfg.class_set))
        self.presence_head = nn.Linear(cfg.d_model, 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.cfg.audio_tower == "mert":
            mem = self.audio(batch["audio_latent"])
            audio_times = batch["audio_times"]
        else:
            mem = self.audio(batch["mel"])
            bsz, t_len, _ = mem.shape
            # uniform audio frame times within chunk window
            t0 = batch["chart_time"][:, 0]
            t1 = batch["chart_time"][:, -1]
            frac = torch.linspace(0, 1, t_len, device=mem.device, dtype=mem.dtype)
            audio_times = t0.unsqueeze(1) + frac.unsqueeze(0) * (t1 - t0).unsqueeze(1)

        mem_mask = None
        if "audio_mask" in batch:
            mem_mask = ~batch["audio_mask"].bool()

        x = self.slot_enc(batch)
        for layer in self.layers:
            x = layer(
                x,
                mem,
                mem_mask,
                chart_time=batch["chart_time"],
                audio_times=audio_times,
                time_bias_lambda=self.cfg.time_bias_lambda,
            )
        return {
            "note_logits": self.head(x),
            "presence_logits": self.presence_head(x).squeeze(-1),
        }

    @property
    def n_slots(self) -> int:
        return SLOTS_PER_CHUNK
