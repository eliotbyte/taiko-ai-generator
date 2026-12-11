"""v0.5 grammar mask for gap + DON/KA event tokens."""

from __future__ import annotations

import torch

from .v05_tokens import (
    V05_MAX_GAP,
    V05_TOK_BOS,
    V05_TOK_DON,
    V05_TOK_EOS,
    V05_TOK_GAP_BASE,
    V05_TOK_KA,
    V05_TOK_PAD,
    V05_VOCAB_SIZE,
)

_TYPE_TOKENS = (V05_TOK_DON, V05_TOK_KA)
_MASK_NINF = -1e9


def _set(mask: torch.Tensor, tok: int) -> None:
    if 0 <= tok < mask.numel():
        mask[tok] = True


def legal_next_mask(prev_token: int) -> torch.Tensor:
    mask = torch.zeros(V05_VOCAB_SIZE, dtype=torch.bool)

    if prev_token in (V05_TOK_PAD, V05_TOK_BOS):
        for g in range(V05_MAX_GAP):
            _set(mask, V05_TOK_GAP_BASE + g)
        _set(mask, V05_TOK_EOS)
        return mask

    if V05_TOK_GAP_BASE <= prev_token < V05_TOK_GAP_BASE + V05_MAX_GAP:
        for g in range(V05_MAX_GAP):
            _set(mask, V05_TOK_GAP_BASE + g)
        for t in _TYPE_TOKENS:
            _set(mask, t)
        return mask

    if prev_token in _TYPE_TOKENS:
        for g in range(V05_MAX_GAP):
            _set(mask, V05_TOK_GAP_BASE + g)
        _set(mask, V05_TOK_EOS)
        return mask

    if prev_token == V05_TOK_EOS:
        _set(mask, V05_TOK_EOS)
        return mask

    for g in range(V05_MAX_GAP):
        _set(mask, V05_TOK_GAP_BASE + g)
    _set(mask, V05_TOK_EOS)
    return mask


def build_grammar_legal_lookup() -> torch.Tensor:
    """[V, V] bool: legal[next, prev] — index as legal[prev, next]."""
    table = torch.zeros(V05_VOCAB_SIZE, V05_VOCAB_SIZE, dtype=torch.bool)
    for prev in range(V05_VOCAB_SIZE):
        table[prev] = legal_next_mask(prev)
    return table


# [prev_token, next_token] lookup; lazy-moved to device in apply_*.
GRAMMAR_LEGAL: torch.Tensor | None = None


def _legal_table(device: torch.device) -> torch.Tensor:
    global GRAMMAR_LEGAL
    if GRAMMAR_LEGAL is None:
        GRAMMAR_LEGAL = build_grammar_legal_lookup()
    return GRAMMAR_LEGAL.to(device)


def apply_grammar_mask(
    logits: torch.Tensor,
    prev_tokens: torch.Tensor,
) -> torch.Tensor:
    """logits [B, V], prev_tokens [B]."""
    legal = _legal_table(logits.device)[prev_tokens]
    return logits.masked_fill(~legal, _MASK_NINF)


def apply_grammar_mask_seq(
    logits: torch.Tensor,
    prev_tokens: torch.Tensor,
) -> torch.Tensor:
    """logits [B, T, V], prev_tokens [B, T] — vectorized, no Python loop."""
    legal = _legal_table(logits.device)[prev_tokens]
    return logits.masked_fill(~legal, _MASK_NINF)
