"""v0.4 AR transformer: audio slot memory + causal token decoder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import (
    V04_D_MODEL,
    V04_MAX_AUDIO_SLOTS,
    V04_MAX_SEQ_LEN,
    V04_N_HEADS,
    V04_N_LAYERS,
    V04_TOK_PAD,
    V04_VOCAB_SIZE,
)
from .v04_grammar import apply_grammar_mask


class ARChartModel(nn.Module):
    """
    Per-slot audio memory + TransformerDecoder for event tokens.

    Train: teacher forcing on token_in → logits for token_out.
    Infer: stepwise decode with grammar mask.
    """

    def __init__(
        self,
        *,
        vocab_size: int = V04_VOCAB_SIZE,
        d_model: int = V04_D_MODEL,
        n_heads: int = V04_N_HEADS,
        n_layers: int = V04_N_LAYERS,
        n_mels: int = 80,
        max_seq_len: int = V04_MAX_SEQ_LEN,
        max_audio_slots: int = V04_MAX_AUDIO_SLOTS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.max_audio_slots = max_audio_slots

        self.audio_proj = nn.Linear(n_mels + 2, d_model)
        self.tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=V04_TOK_PAD)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.audio_pos = nn.Embedding(max_audio_slots, d_model)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        slot_mel: (B, S, 80), slot_onset/beat_idx: (B, S)
        audio_mask: (B, S) 1=valid
        """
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
        pos = torch.arange(s_len, device=mem.device).clamp(max=self.max_audio_slots - 1)
        mem = mem + self.audio_pos(pos).unsqueeze(0)
        # key_padding_mask: True = ignore
        kpm = audio_mask == 0
        return mem, kpm

    def forward(
        self,
        *,
        token_in: torch.Tensor,
        token_pad_mask: torch.Tensor,
        slot_mel: torch.Tensor,
        slot_onset: torch.Tensor,
        slot_beat_idx: torch.Tensor,
        audio_mask: torch.Tensor,
        apply_grammar: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        token_in: (B, T) input ids (BOS.., no EOS at end)
        token_pad_mask: (B, T) 1=valid
        Returns logits (B, T, vocab) predicting next token at each step.
        """
        bsz, t_len = token_in.shape
        mem, mem_kpm = self.encode_audio(
            slot_mel, slot_onset, slot_beat_idx, audio_mask
        )

        pos = torch.arange(t_len, device=token_in.device).unsqueeze(0).expand(bsz, -1)
        tgt = self.tok_embed(token_in) + self.pos_embed(pos.clamp(max=self.max_seq_len - 1))

        tgt_kpm = token_pad_mask == 0
        # causal mask
        causal = nn.Transformer.generate_square_subsequent_mask(
            t_len, device=token_in.device
        )
        h = self.decoder(
            tgt,
            mem,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_kpm,
            memory_key_padding_mask=mem_kpm,
        )
        logits = self.out(h)

        if apply_grammar:
            # mask step t based on token_in[t] (predict next after token_in[t])
            for t in range(t_len):
                prev = token_in[:, t]
                logits[:, t, :] = apply_grammar_mask(
                    logits[:, t, :], prev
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
        max_steps: int | None = None,
    ) -> torch.Tensor:
        """Greedy decode with grammar mask. Returns (B, L) token ids."""
        from .constants import V04_TOK_BOS, V04_TOK_EOS

        max_steps = max_steps or self.max_seq_len
        bsz = slot_mel.shape[0]
        device = slot_mel.device
        mem, mem_kpm = self.encode_audio(
            slot_mel, slot_onset, slot_beat_idx, audio_mask
        )

        tokens = torch.full((bsz, 1), V04_TOK_BOS, dtype=torch.long, device=device)
        for _ in range(max_steps - 1):
            t_len = tokens.shape[1]
            pos = torch.arange(t_len, device=device).unsqueeze(0).expand(bsz, -1)
            tgt = self.tok_embed(tokens) + self.pos_embed(pos.clamp(max=self.max_seq_len - 1))
            causal = nn.Transformer.generate_square_subsequent_mask(
                t_len, device=device
            )
            h = self.decoder(
                tgt,
                mem,
                tgt_mask=causal,
                memory_key_padding_mask=mem_kpm,
            )
            logits = self.out(h[:, -1, :])
            logits = apply_grammar_mask(logits, tokens[:, -1])
            next_tok = logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_tok], dim=1)
            if (next_tok == V04_TOK_EOS).all():
                break
        return tokens


def ar_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    """logits (B,T,V), targets (B,T), mask 1=valid."""
    bsz, t_len, voc = logits.shape
    loss = F.cross_entropy(
        logits.reshape(bsz * t_len, voc),
        targets.reshape(bsz * t_len),
        reduction="none",
    )
    loss = loss.view(bsz, t_len)
    m = target_mask.float()
    return (loss * m).sum() / m.sum().clamp(min=1.0)
