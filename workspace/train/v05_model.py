"""v0.5 AR transformer: audio cross-attn + DON/KA event tokens + difficulty conditioning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import V04_D_MODEL, V04_MAX_AUDIO_SLOTS, V04_MAX_SEQ_LEN, V04_N_HEADS, V04_N_LAYERS
from .v05_grammar import apply_grammar_mask, apply_grammar_mask_seq
from .v05_tokens import V05_TOK_BOS, V05_TOK_EOS, V05_TOK_KA, V05_TOK_PAD, V05_VOCAB_SIZE


class V05ARChartModel(nn.Module):
    """
    Like v0.4 ARChartModel, but:
      - vocab: DON/KA + GAP
      - adds scalar difficulty conditioning
    """

    def __init__(
        self,
        *,
        vocab_size: int = V05_VOCAB_SIZE,
        d_model: int = V04_D_MODEL,
        n_heads: int = V04_N_HEADS,
        n_layers: int = V04_N_LAYERS,
        n_mels: int = 80,
        max_seq_len: int = V04_MAX_SEQ_LEN,
        max_audio_slots: int = V04_MAX_AUDIO_SLOTS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.max_seq_len = int(max_seq_len)
        self.max_audio_slots = int(max_audio_slots)

        self.audio_proj = nn.Linear(n_mels + 2, d_model)
        self.tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=V05_TOK_PAD)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.audio_pos = nn.Embedding(max_audio_slots, d_model)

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
        pos = torch.arange(s_len, device=mem.device).clamp(max=self.max_audio_slots - 1)
        mem = mem + self.audio_pos(pos).unsqueeze(0)

        d = difficulty.reshape(bsz, 1, 1).to(mem.dtype)
        mem = mem + self.diff_proj(d)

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
        difficulty: torch.Tensor,
        apply_grammar: bool = False,
    ) -> dict[str, torch.Tensor]:
        bsz, t_len = token_in.shape
        mem, mem_kpm = self.encode_audio(
            slot_mel, slot_onset, slot_beat_idx, audio_mask, difficulty
        )

        pos = torch.arange(t_len, device=token_in.device).unsqueeze(0).expand(bsz, -1)
        tgt = self.tok_embed(token_in) + self.pos_embed(pos.clamp(max=self.max_seq_len - 1))
        d = difficulty.reshape(bsz, 1, 1).to(tgt.dtype)
        tgt = tgt + self.diff_proj(d)

        tgt_kpm = token_pad_mask == 0
        causal = nn.Transformer.generate_square_subsequent_mask(t_len, device=token_in.device)
        h = self.decoder(
            tgt,
            mem,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_kpm,
            memory_key_padding_mask=mem_kpm,
        )
        logits = self.out(h)

        if apply_grammar:
            logits = apply_grammar_mask_seq(logits, token_in)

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
        max_steps = int(max_steps or self.max_seq_len)
        bsz = slot_mel.shape[0]
        device = slot_mel.device
        mem, mem_kpm = self.encode_audio(
            slot_mel, slot_onset, slot_beat_idx, audio_mask, difficulty
        )

        tokens = torch.full((bsz, 1), V05_TOK_BOS, dtype=torch.long, device=device)
        for _ in range(max_steps - 1):
            t_len = tokens.shape[1]
            pos = torch.arange(t_len, device=device).unsqueeze(0).expand(bsz, -1)
            tgt = self.tok_embed(tokens) + self.pos_embed(pos.clamp(max=self.max_seq_len - 1))
            d = difficulty.reshape(bsz, 1, 1).to(tgt.dtype)
            tgt = tgt + self.diff_proj(d)

            causal = nn.Transformer.generate_square_subsequent_mask(t_len, device=device)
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
            if (next_tok == V05_TOK_EOS).all():
                break
        return tokens


def ar_ce_loss(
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
    w = torch.ones(V05_VOCAB_SIZE, device=device)
    w[V05_TOK_KA] = float(ka_weight)
    return w

