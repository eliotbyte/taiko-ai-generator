"""Musical metadata → slot query vectors (Q2 fixed features)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..constants import N_STAGES, SUBDIV_PER_BEAT


def _fourier_time(t: torch.Tensor, n_freq: int = 8) -> torch.Tensor:
    """t: [B, S] seconds → [B, S, 2*n_freq]."""
    freqs = (2.0 ** torch.arange(n_freq, device=t.device, dtype=t.dtype)) * math.pi
    x = t.unsqueeze(-1) * freqs
    return torch.cat([x.sin(), x.cos()], dim=-1)


def _sincos(idx: torch.Tensor, period: int) -> torch.Tensor:
    """idx: [B, S] int → [B, S, 2]."""
    ang = 2.0 * math.pi * idx.float() / float(period)
    return torch.stack([ang.sin(), ang.cos()], dim=-1)


class SlotFeatureEncoder(nn.Module):
    """
    Per-slot metadata embedding.

    Expects batch keys: chart_time, subdiv_idx, beat_in_measure, bpm_local,
    position_frac, gogo, stage (difficulty id).
    """

    def __init__(self, d_model: int = 256, n_freq: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        raw_dim = 2 * n_freq + 2 + 2 + 3  # fourier + phase + beat + scalars
        self.diff_emb = nn.Embedding(N_STAGES, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(raw_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        bsz, n_slots = batch["chart_time"].shape
        pos = batch["position_frac"].view(bsz, 1).expand(bsz, n_slots)
        feats = torch.cat(
            [
                _fourier_time(batch["chart_time"]),
                _sincos(batch["subdiv_idx"], SUBDIV_PER_BEAT),
                _sincos(batch["beat_in_measure"], 4),
                torch.log(batch["bpm_local"].clamp(min=1e-3) / 120.0).unsqueeze(-1),
                pos.unsqueeze(-1),
                batch["gogo"].float().unsqueeze(-1),
            ],
            dim=-1,
        )
        h = self.mlp(feats)
        h = h + self.diff_emb(batch["stage"].long()).unsqueeze(1)
        return h
