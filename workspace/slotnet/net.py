"""SlotNet: mel CNN (10 ms frames) → gather at 16th slots → bidirectional Transformer → heads.

Heads: presence (is there a hit in this slot) and type (DON vs KA, trained on hit slots only).
No autoregression: the model sees the whole window of audio in both directions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import N_MELS


@dataclass
class NetConfig:
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.1
    cnn_channels: tuple[int, int, int] = (16, 32, 64)
    pool_radius: int = 2  # max over ±2 frames (±20 ms) around the slot frame
    n_courses: int = 4

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cnn_channels"] = list(self.cnn_channels)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> NetConfig:
        d = dict(d)
        d["cnn_channels"] = tuple(d["cnn_channels"])
        return cls(**d)


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
        )
        self.pool = nn.MaxPool2d((1, 2))  # pool frequency only, keep 10 ms time resolution

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(x))


class _TemporalBlock(nn.Module):
    def __init__(self, d: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, D]
        h = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.drop(F.gelu(h))


class FrameEncoder(nn.Module):
    """[B, T, 80] mel → [B, T, D]; receptive field ≈ ±21 frames (±210 ms)."""

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        chans = (1, *cfg.cnn_channels)
        self.cnn = nn.Sequential(*[_ConvBlock(a, b) for a, b in zip(chans[:-1], chans[1:])])
        freq = N_MELS // (2 ** len(cfg.cnn_channels))
        self.proj = nn.Linear(cfg.cnn_channels[-1] * freq, cfg.d_model)
        self.temporal = nn.Sequential(*[_TemporalBlock(cfg.d_model, d, cfg.dropout) for d in (1, 2, 4, 8)])

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.cnn(mel.unsqueeze(1))  # [B, C, T, F']
        b, c, t, f = x.shape
        x = self.proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))
        return self.temporal(x)


def _sinusoid(n: int, d: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class SlotNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or NetConfig()
        self.frames = FrameEncoder(cfg)
        self.subdiv_emb = nn.Embedding(4, cfg.d_model)
        self.beat_emb = nn.Embedding(4, cfg.d_model)
        self.course_emb = nn.Embedding(cfg.n_courses, cfg.d_model)
        self.bpm_proj = nn.Linear(1, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, cfg.d_model * 4, cfg.dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.context = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.presence_head = nn.Linear(cfg.d_model, 1)
        self.type_head = nn.Linear(cfg.d_model, 2)  # 0 = DON, 1 = KA

    def gather(self, feats: torch.Tensor, slot_frame: torch.Tensor) -> torch.Tensor:
        """Max-pool frame features over ±pool_radius around each slot frame. [B, S, D]"""
        t = feats.shape[1]
        r = self.cfg.pool_radius
        offs = torch.arange(-r, r + 1, device=feats.device)
        idx = (slot_frame.unsqueeze(-1) + offs).clamp(0, t - 1)  # [B, S, K]
        b, s, k = idx.shape
        g = torch.gather(feats, 1, idx.reshape(b, s * k, 1).expand(-1, -1, feats.shape[2]))
        return g.reshape(b, s, k, -1).amax(dim=2)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        feats = self.frames(batch["mel"])
        x = self.gather(feats, batch["slot_frame"])
        x = (
            x
            + self.subdiv_emb(batch["subdiv"])
            + self.beat_emb(batch["beat"])
            + self.bpm_proj(batch["log_bpm"].unsqueeze(-1))
            + self.course_emb(batch["course"]).unsqueeze(1)
            + _sinusoid(x.shape[1], x.shape[2], x.device)
        )
        x = self.context(x, src_key_padding_mask=~batch["slot_mask"])
        x = self.norm(x)
        return {"presence": self.presence_head(x).squeeze(-1), "type": self.type_head(x)}


def slotnet_loss(out: dict[str, torch.Tensor], labels: torch.Tensor, type_weight: float = 1.0) -> dict[str, torch.Tensor]:
    """labels: -1 ignore, 0 rest, 1 DON, 2 KA."""
    valid = labels >= 0
    hit = labels > 0
    pres = F.binary_cross_entropy_with_logits(out["presence"][valid].float(), hit[valid].float())
    if hit.any():
        typ = F.cross_entropy(out["type"][hit].float(), labels[hit] - 1)
    else:
        typ = out["type"].sum() * 0.0
    return {"loss": pres + type_weight * typ, "presence": pres, "type": typ}
