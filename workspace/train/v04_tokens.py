"""v0.4 event token codec: gap + full Normal types (BIG/ROLL/BALLOON)."""

from __future__ import annotations

import numpy as np

from .constants import (
    V04_MAX_GAP,
    V04_MAX_SEQ_LEN,
    V04_TOK_BALLOON,
    V04_TOK_BOS,
    V04_TOK_DON,
    V04_TOK_DON_BIG,
    V04_TOK_EOS,
    V04_TOK_GAP_BASE,
    V04_TOK_KA,
    V04_TOK_KA_BIG,
    V04_TOK_PAD,
    V04_TOK_ROLL_BIG,
    V04_TOK_ROLL_END,
    V04_TOK_ROLL_START,
)
from .v04_labels import N_V04_CLASSES, V04_TO_IDX

_V04_TO_TOK: dict[int, int] = {
    V04_TO_IDX["DON"]: V04_TOK_DON,
    V04_TO_IDX["KA"]: V04_TOK_KA,
    V04_TO_IDX["DON_BIG"]: V04_TOK_DON_BIG,
    V04_TO_IDX["KA_BIG"]: V04_TOK_KA_BIG,
    V04_TO_IDX["ROLL_START"]: V04_TOK_ROLL_START,
    V04_TO_IDX["ROLL_BIG"]: V04_TOK_ROLL_BIG,
    V04_TO_IDX["ROLL_END"]: V04_TOK_ROLL_END,
    V04_TO_IDX["BALLOON_START"]: V04_TOK_BALLOON,
}

_TOK_TO_V04: dict[int, int] = {v: k for k, v in _V04_TO_TOK.items()}


def gap_advance(tok: int) -> int:
    return tok - V04_TOK_GAP_BASE + 1


def _gap_token(delta: int) -> int:
    if delta < 0 or delta >= V04_MAX_GAP:
        raise ValueError(f"gap {delta} out of [0, {V04_MAX_GAP})")
    return V04_TOK_GAP_BASE + delta


def labels_to_event_tokens(
    labels: np.ndarray,
    *,
    max_seq_len: int = V04_MAX_SEQ_LEN,
) -> np.ndarray:
    """labels: (S,) v04 class indices (0=REST)."""
    tokens: list[int] = [V04_TOK_BOS]
    prev = -1
    for i, lbl in enumerate(labels.astype(np.int64, copy=False)):
        if lbl <= 0 or lbl >= N_V04_CLASSES:
            continue
        tok_type = _V04_TO_TOK.get(int(lbl))
        if tok_type is None:
            continue
        remaining = i - prev - 1
        while remaining >= V04_MAX_GAP:
            tokens.append(_gap_token(V04_MAX_GAP - 1))
            remaining -= V04_MAX_GAP
            if len(tokens) >= max_seq_len - 1:
                tokens.append(V04_TOK_EOS)
                return np.array(tokens[:max_seq_len], dtype=np.int64)
        tokens.extend([_gap_token(remaining), tok_type])
        prev = i
        if len(tokens) >= max_seq_len - 1:
            break
    tokens.append(V04_TOK_EOS)
    return np.array(tokens[:max_seq_len], dtype=np.int64)


def event_tokens_to_labels(
    tokens: np.ndarray | list[int],
    n_slots: int,
) -> np.ndarray:
    """Decode → v04 class indices per slot."""
    out = np.zeros(n_slots, dtype=np.int64)
    pos = -1
    if isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()

    for tok in tokens:
        if tok in (V04_TOK_PAD, V04_TOK_BOS):
            continue
        if tok == V04_TOK_EOS:
            break
        if V04_TOK_GAP_BASE <= tok < V04_TOK_GAP_BASE + V04_MAX_GAP:
            pos += gap_advance(tok)
        elif tok in _TOK_TO_V04:
            if 0 <= pos < n_slots:
                out[pos] = _TOK_TO_V04[tok]
    return out


def pad_token_batch(
    sequences: list[np.ndarray],
    *,
    max_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    max_len = max_len or max(len(s) for s in sequences)
    max_len = min(max_len, V04_MAX_SEQ_LEN)
    bsz = len(sequences)
    ids = np.full((bsz, max_len), V04_TOK_PAD, dtype=np.int64)
    mask = np.zeros((bsz, max_len), dtype=np.float32)
    for i, seq in enumerate(sequences):
        n = min(len(seq), max_len)
        ids[i, :n] = seq[:n]
        mask[i, :n] = 1.0
    return ids, mask
