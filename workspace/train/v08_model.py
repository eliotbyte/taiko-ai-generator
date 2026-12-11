"""v0.8 frame-sync AR: split onset (REST/HIT) + type (DON/KA) heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import V04_D_MODEL, V04_MAX_AUDIO_SLOTS, V04_N_HEADS, V04_N_LAYERS
from .v07_tokens import V07_TOK_REST, V07_VOCAB_SIZE

V08_TOK_REST = 0
V08_TOK_DON = 1
V08_TOK_KA = 2
V08_VOCAB_SIZE = V07_VOCAB_SIZE  # 3 — same export labels


def _sample_v08_type(
    logits: torch.Tensor,
    *,
    type_temperature: float,
    type_top_p: float,
    forbidden_type: int | None,
    generator: torch.Generator | None,
) -> int:
    """Sample a DON/KA token (1/2) from one pair of type logits."""
    probs = torch.softmax(logits / type_temperature, dim=-1)
    if type_top_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(descending=True)
        keep = sorted_probs.cumsum(dim=0) - sorted_probs <= type_top_p
        keep[0] = True
        filtered = torch.zeros_like(probs)
        filtered[sorted_idx[keep]] = probs[sorted_idx[keep]]
        probs = filtered / filtered.sum()

    if forbidden_type is not None:
        probs = probs.clone()
        probs[forbidden_type - 1] = 0
        probs = probs / probs.sum()

    return int(torch.multinomial(probs, 1, generator=generator).item()) + 1


def decode_v08_logits(
    onset_logits: torch.Tensor,
    type_logits: torch.Tensor,
    *,
    hit_threshold: float = 0.45,
    type_temperature: float = 0.85,
    type_top_p: float = 1.0,
    max_same_hit_run: int = 2,
    seed: int | None = None,
) -> torch.Tensor:
    """
    Two-stage decode per slot with bounded stochastic type selection.

    Onset timing remains thresholded. For every selected hit, DON/KA is sampled
    from temperature-scaled type logits. A seeded generator makes a decode
    reproducible, and the run guard prevents a third identical hit type in a
    row without adding any new hits.

    Returns (B, T) v01 labels: REST=0, DON=1, KA=2.
    """
    if type_temperature <= 0:
        raise ValueError("type_temperature must be > 0")
    if not 0 < type_top_p <= 1:
        raise ValueError("type_top_p must be in (0, 1]")
    if max_same_hit_run < 0:
        raise ValueError("max_same_hit_run must be >= 0")

    hit_prob = torch.sigmoid(onset_logits.squeeze(-1))
    is_hit = hit_prob >= hit_threshold
    out = torch.zeros_like(is_hit, dtype=torch.long)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=type_logits.device)
        generator.manual_seed(seed)

    for batch_idx in range(type_logits.shape[0]):
        previous_type = V08_TOK_REST
        same_type_run = 0
        for slot_idx in range(type_logits.shape[1]):
            if not is_hit[batch_idx, slot_idx]:
                previous_type = V08_TOK_REST
                same_type_run = 0
                continue

            forbidden_type = (
                previous_type
                if max_same_hit_run and same_type_run >= max_same_hit_run
                else None
            )
            token = _sample_v08_type(
                type_logits[batch_idx, slot_idx],
                type_temperature=type_temperature,
                type_top_p=type_top_p,
                forbidden_type=forbidden_type,
                generator=generator,
            )
            out[batch_idx, slot_idx] = token
            if token == previous_type:
                same_type_run += 1
            else:
                previous_type = token
                same_type_run = 1

    return out


def v08_loss(
    onset_logits: torch.Tensor,
    type_logits: torch.Tensor,
    targets: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    ka_weight: float = 3.0,
    ka_mass_weight: float = 1.0,
    density_weight: float = 0.3,
    pos_weight: float | None = None,
) -> torch.Tensor:
    """
    Combined loss:
      - onset BCE (REST vs HIT)
      - type CE on GT hit slots only
      - Ka mass penalty when predicted Ka << GT Ka
      - density penalty |pred hit rate - GT hit rate|
    """
    m = target_mask.float()
    valid = m.sum().clamp(min=1.0)

    gt_hit = (targets > 0).float()
    onset_flat = onset_logits.squeeze(-1)

    if pos_weight is None:
        n_hit = (gt_hit * m).sum()
        n_rest = ((1.0 - gt_hit) * m).sum()
        pos_weight_val = (n_rest / n_hit.clamp(min=1.0)).clamp(max=20.0)
    else:
        pos_weight_val = torch.tensor(pos_weight, device=onset_logits.device)

    pw = pos_weight_val.to(onset_logits.dtype)
    onset_bce = F.binary_cross_entropy_with_logits(
        onset_flat,
        gt_hit,
        reduction="none",
        pos_weight=pw,
    )
    onset_loss = (onset_bce * m).sum() / valid

    hit_mask = (targets > 0) & (target_mask > 0)
    type_loss = onset_logits.new_zeros(())
    if hit_mask.any():
        type_targets = (targets[hit_mask] - 1).clamp(min=0, max=1)
        type_w = torch.tensor([1.0, float(ka_weight)], device=type_logits.device)
        type_loss = F.cross_entropy(
            type_logits[hit_mask],
            type_targets,
            weight=type_w,
        )

    hit_prob = torch.sigmoid(onset_flat)
    type_prob = F.softmax(type_logits, dim=-1)
    pred_ka_mass = (hit_prob * type_prob[..., 1] * m).sum()
    gt_ka_mass = ((targets == V08_TOK_KA).float() * m).sum()
    ka_mass_loss = F.relu(gt_ka_mass - pred_ka_mass) / valid

    pred_density = (hit_prob * m).sum() / valid
    gt_density = (gt_hit * m).sum() / valid
    density_loss = (pred_density - gt_density).abs()

    return (
        onset_loss
        + type_loss
        + ka_mass_weight * ka_mass_loss
        + density_weight * density_loss
    )


class V08SlotARModel(nn.Module):
    """
    Causal AR over fixed grid slots with split heads.
    Each decode step i gets direct audio injection from memory[i] before cross-attn.
    """

    def __init__(
        self,
        *,
        vocab_size: int = V08_VOCAB_SIZE,
        d_model: int = V04_D_MODEL,
        n_heads: int = V04_N_HEADS,
        n_layers: int = V04_N_LAYERS,
        n_mels: int = 80,
        max_slots: int = V04_MAX_AUDIO_SLOTS,
        dropout: float = 0.1,
        hit_threshold: float = 0.45,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.max_slots = int(max_slots)
        self.hit_threshold = float(hit_threshold)

        self.audio_proj = nn.Linear(n_mels + 2, d_model)
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_slots, d_model)
        self.diff_proj = nn.Linear(1, d_model)

        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.onset_head = nn.Linear(d_model, 1)
        self.type_head = nn.Linear(d_model, 2)

    def encode_audio(
        self,
        slot_mel: torch.Tensor,
        slot_onset: torch.Tensor,
        slot_beat_idx: torch.Tensor,
        audio_mask: torch.Tensor,
        difficulty: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, s_len, _ = slot_mel.shape
        feat = torch.cat(
            [
                slot_mel,
                slot_onset.unsqueeze(-1),
                slot_beat_idx.unsqueeze(-1),
            ],
            dim=-1,
        )
        mem = self.audio_proj(feat)
        pos = torch.arange(s_len, device=mem.device).clamp(max=self.max_slots - 1)
        mem = mem + self.pos_embed(pos).unsqueeze(0)

        d = difficulty.reshape(bsz, 1, 1).to(mem.dtype)
        mem = mem + self.diff_proj(d)

        kpm = audio_mask == 0
        return mem, kpm

    def _decode_hidden(
        self,
        *,
        token_in: torch.Tensor,
        mem: torch.Tensor,
        mem_kpm: torch.Tensor,
        difficulty: torch.Tensor,
        slot_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, t_len = token_in.shape
        pos = torch.arange(t_len, device=token_in.device).unsqueeze(0).expand(bsz, -1)
        tgt = self.tok_embed(token_in) + self.pos_embed(pos.clamp(max=self.max_slots - 1))
        d = difficulty.reshape(bsz, 1, 1).to(tgt.dtype)
        tgt = tgt + self.diff_proj(d)

        if t_len <= mem.shape[1]:
            tgt = tgt + mem[:, :t_len, :]
        else:
            pad = mem.new_zeros(bsz, t_len - mem.shape[1], mem.shape[2])
            tgt = tgt + torch.cat([mem, pad], dim=1)

        tgt_kpm = None
        if slot_mask is not None:
            tgt_kpm = slot_mask[:, :t_len] == 0

        causal = nn.Transformer.generate_square_subsequent_mask(t_len, device=token_in.device)
        return self.decoder(
            tgt,
            mem,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_kpm,
            memory_key_padding_mask=mem_kpm,
        )

    def _heads(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "onset_logits": self.onset_head(h),
            "type_logits": self.type_head(h),
        }

    def forward(
        self,
        *,
        token_in: torch.Tensor,
        slot_mel: torch.Tensor,
        slot_onset: torch.Tensor,
        slot_beat_idx: torch.Tensor,
        audio_mask: torch.Tensor,
        difficulty: torch.Tensor,
        slot_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        mem, mem_kpm = self.encode_audio(
            slot_mel, slot_onset, slot_beat_idx, audio_mask, difficulty
        )
        h = self._decode_hidden(
            token_in=token_in,
            mem=mem,
            mem_kpm=mem_kpm,
            difficulty=difficulty,
            slot_mask=slot_mask if slot_mask is not None else audio_mask,
        )
        return self._heads(h)

    @torch.no_grad()
    def generate(
        self,
        *,
        slot_mel: torch.Tensor,
        slot_onset: torch.Tensor,
        slot_beat_idx: torch.Tensor,
        audio_mask: torch.Tensor,
        difficulty: torch.Tensor,
        max_steps: int | None = None,
        hit_threshold: float | None = None,
        type_temperature: float = 0.85,
        type_top_p: float = 1.0,
        max_same_hit_run: int = 2,
        seed: int | None = None,
    ) -> torch.Tensor:
        max_steps = int(max_steps or self.max_slots)
        bsz = slot_mel.shape[0]
        device = slot_mel.device
        threshold = self.hit_threshold if hit_threshold is None else hit_threshold
        if type_temperature <= 0:
            raise ValueError("type_temperature must be > 0")
        if not 0 < type_top_p <= 1:
            raise ValueError("type_top_p must be in (0, 1]")
        if max_same_hit_run < 0:
            raise ValueError("max_same_hit_run must be >= 0")

        mem, mem_kpm = self.encode_audio(
            slot_mel, slot_onset, slot_beat_idx, audio_mask, difficulty
        )

        n_slots = int(audio_mask.sum(dim=1).max().item())
        n_slots = min(max(n_slots, 1), max_steps)

        token_in = torch.full((bsz, 1), V07_TOK_REST, dtype=torch.long, device=device)
        generated_parts: list[torch.Tensor] = []
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
        previous_types = [V08_TOK_REST] * bsz
        same_type_runs = [0] * bsz

        for _ in range(n_slots):
            h = self._decode_hidden(
                token_in=token_in,
                mem=mem,
                mem_kpm=mem_kpm,
                difficulty=difficulty,
            )
            heads = self._heads(h[:, -1:, :])
            is_hit = torch.sigmoid(heads["onset_logits"].squeeze(-1)) >= threshold
            next_tok = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            for batch_idx in range(bsz):
                if not is_hit[batch_idx, 0]:
                    previous_types[batch_idx] = V08_TOK_REST
                    same_type_runs[batch_idx] = 0
                    continue
                forbidden_type = (
                    previous_types[batch_idx]
                    if max_same_hit_run and same_type_runs[batch_idx] >= max_same_hit_run
                    else None
                )
                token = _sample_v08_type(
                    heads["type_logits"][batch_idx, 0],
                    type_temperature=type_temperature,
                    type_top_p=type_top_p,
                    forbidden_type=forbidden_type,
                    generator=generator,
                )
                next_tok[batch_idx, 0] = token
                if token == previous_types[batch_idx]:
                    same_type_runs[batch_idx] += 1
                else:
                    previous_types[batch_idx] = token
                    same_type_runs[batch_idx] = 1
            generated_parts.append(next_tok)
            token_in = torch.cat([token_in, next_tok], dim=1)

        return torch.cat(generated_parts, dim=1)
