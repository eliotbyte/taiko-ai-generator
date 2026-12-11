"""v0.7 frame-sync AR: decoder position i == audio slot i (+ slot-aligned audio residual)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import V04_D_MODEL, V04_MAX_AUDIO_SLOTS, V04_N_HEADS, V04_N_LAYERS
from .v07_tokens import V07_TOK_REST, V07_VOCAB_SIZE


class V07SlotARModel(nn.Module):
    """
    Causal AR over fixed grid slots.
    Each decode step i gets direct audio injection from memory[i] before cross-attn.
    """

    def __init__(
        self,
        *,
        vocab_size: int = V07_VOCAB_SIZE,
        d_model: int = V04_D_MODEL,
        n_heads: int = V04_N_HEADS,
        n_layers: int = V04_N_LAYERS,
        n_mels: int = 80,
        max_slots: int = V04_MAX_AUDIO_SLOTS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.max_slots = int(max_slots)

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
        self.out = nn.Linear(d_model, vocab_size)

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

    def _decode(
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

        # Slot-aligned audio grounding: position i sees mem[i] before cross-attn.
        if t_len <= mem.shape[1]:
            tgt = tgt + mem[:, :t_len, :]
        else:
            pad = mem.new_zeros(bsz, t_len - mem.shape[1], mem.shape[2])
            tgt = tgt + torch.cat([mem, pad], dim=1)

        tgt_kpm = None
        if slot_mask is not None:
            tgt_kpm = slot_mask[:, :t_len] == 0

        causal = nn.Transformer.generate_square_subsequent_mask(t_len, device=token_in.device)
        h = self.decoder(
            tgt,
            mem,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_kpm,
            memory_key_padding_mask=mem_kpm,
        )
        return self.out(h)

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
        logits = self._decode(
            token_in=token_in,
            mem=mem,
            mem_kpm=mem_kpm,
            difficulty=difficulty,
            slot_mask=slot_mask if slot_mask is not None else audio_mask,
        )
        return {"logits": logits}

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
    ) -> torch.Tensor:
        max_steps = int(max_steps or self.max_slots)
        bsz = slot_mel.shape[0]
        device = slot_mel.device
        mem, mem_kpm = self.encode_audio(
            slot_mel, slot_onset, slot_beat_idx, audio_mask, difficulty
        )

        n_slots = int(audio_mask.sum(dim=1).max().item())
        n_slots = min(max(n_slots, 1), max_steps)

        token_in = torch.full((bsz, 1), V07_TOK_REST, dtype=torch.long, device=device)
        preds: list[torch.Tensor] = []

        for _ in range(n_slots):
            logits = self._decode(
                token_in=token_in,
                mem=mem,
                mem_kpm=mem_kpm,
                difficulty=difficulty,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1)
            preds.append(next_tok)
            token_in = torch.cat([token_in, next_tok.unsqueeze(1)], dim=1)

        return torch.stack(preds, dim=1)


def slot_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, t_len, voc = logits.shape
    loss = F.cross_entropy(
        logits.reshape(bsz * t_len, voc),
        targets.reshape(bsz * t_len),
        reduction="none",
        weight=class_weights,
    ).view(bsz, t_len)
    m = target_mask.float()
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def default_class_weights(
    *,
    ka_weight: float = 2.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    from .v07_tokens import V07_TOK_DON, V07_TOK_KA

    w = torch.ones(V07_VOCAB_SIZE, device=device)
    w[V07_TOK_KA] = float(ka_weight)
    return w
