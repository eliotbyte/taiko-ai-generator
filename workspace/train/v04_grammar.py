"""v0.4 grammar mask for gap + full event types."""

from __future__ import annotations

import torch

from .constants import (
    V04_MAX_GAP,
    V04_TOK_BOS,
    V04_TOK_EOS,
    V04_TOK_GAP_BASE,
    V04_TOK_PAD,
    V04_TYPE_TOKENS,
    V04_VOCAB_SIZE,
)


def _set(mask: torch.Tensor, tok: int) -> None:
    if 0 <= tok < mask.numel():
        mask[tok] = True


def legal_next_mask(prev_token: int) -> torch.Tensor:
    mask = torch.zeros(V04_VOCAB_SIZE, dtype=torch.bool)

    if prev_token in (V04_TOK_PAD, V04_TOK_BOS):
        for g in range(V04_MAX_GAP):
            _set(mask, V04_TOK_GAP_BASE + g)
        _set(mask, V04_TOK_EOS)
        return mask

    if V04_TOK_GAP_BASE <= prev_token < V04_TOK_GAP_BASE + V04_MAX_GAP:
        for g in range(V04_MAX_GAP):
            _set(mask, V04_TOK_GAP_BASE + g)
        for t in V04_TYPE_TOKENS:
            _set(mask, t)
        return mask

    if prev_token in V04_TYPE_TOKENS:
        for g in range(V04_MAX_GAP):
            _set(mask, V04_TOK_GAP_BASE + g)
        _set(mask, V04_TOK_EOS)
        return mask

    if prev_token == V04_TOK_EOS:
        _set(mask, V04_TOK_EOS)
        return mask

    for g in range(V04_MAX_GAP):
        _set(mask, V04_TOK_GAP_BASE + g)
    _set(mask, V04_TOK_EOS)
    return mask


def apply_grammar_mask(
    logits: torch.Tensor,
    prev_tokens: torch.Tensor,
) -> torch.Tensor:
    out = logits.clone()
    for b in range(logits.shape[0]):
        prev = int(prev_tokens[b].item())
        legal = legal_next_mask(prev)
        illegal = ~legal.to(logits.device)
        out[b, illegal] = -1e9
    return out
