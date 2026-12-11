"""v0.5 event token codec: gap + DON/KA only (difficulty-conditioned)."""

from __future__ import annotations

import numpy as np

# Token ids (keep contiguous, small vocab)
V05_TOK_PAD = 0
V05_TOK_BOS = 1
V05_TOK_EOS = 2
V05_TOK_DON = 3
V05_TOK_KA = 4
V05_TOK_GAP_BASE = 5  # GAP_0 .. GAP_31

V05_MAX_GAP = 32
V05_VOCAB_SIZE = V05_TOK_GAP_BASE + V05_MAX_GAP  # 37


def gap_advance(tok: int) -> int:
    return tok - V05_TOK_GAP_BASE + 1


def _gap_token(delta: int) -> int:
    if delta < 0 or delta >= V05_MAX_GAP:
        raise ValueError(f"gap {delta} out of [0, {V05_MAX_GAP})")
    return V05_TOK_GAP_BASE + delta


def donka_labels_to_event_tokens(
    labels: np.ndarray,
    *,
    max_seq_len: int,
) -> np.ndarray:
    """
    labels: (S,) v0.1 label indices (0=REST, 1=DON, 2=KA)
    Emits [BOS, (GAP_k, TYPE)*, EOS]
    """
    tokens: list[int] = [V05_TOK_BOS]
    prev = -1
    for i, lbl in enumerate(labels.astype(np.int64, copy=False)):
        if lbl == 1:
            tok_type = V05_TOK_DON
        elif lbl == 2:
            tok_type = V05_TOK_KA
        else:
            continue

        remaining = i - prev - 1
        while remaining >= V05_MAX_GAP:
            tokens.append(_gap_token(V05_MAX_GAP - 1))
            remaining -= V05_MAX_GAP
            if len(tokens) >= max_seq_len - 1:
                tokens.append(V05_TOK_EOS)
                return np.array(tokens[:max_seq_len], dtype=np.int64)

        tokens.extend([_gap_token(remaining), tok_type])
        prev = i
        if len(tokens) >= max_seq_len - 1:
            break

    tokens.append(V05_TOK_EOS)
    return np.array(tokens[:max_seq_len], dtype=np.int64)


def event_tokens_to_v01_labels(
    tokens: np.ndarray | list[int],
    *,
    n_slots: int,
) -> np.ndarray:
    """
    Decode token stream back to v0.1 labels per slot: 0=REST, 1=DON, 2=KA.
    """
    out = np.zeros(int(n_slots), dtype=np.int64)
    pos = -1
    if isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()

    for tok in tokens:
        if tok in (V05_TOK_PAD, V05_TOK_BOS):
            continue
        if tok == V05_TOK_EOS:
            break
        if V05_TOK_GAP_BASE <= tok < V05_TOK_GAP_BASE + V05_MAX_GAP:
            pos += gap_advance(int(tok))
            continue
        if tok == V05_TOK_DON:
            if 0 <= pos < n_slots:
                out[pos] = 1
            continue
        if tok == V05_TOK_KA:
            if 0 <= pos < n_slots:
                out[pos] = 2
            continue
    return out


def pad_token_batch(
    sequences: list[np.ndarray],
    *,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    bsz = len(sequences)
    ids = np.full((bsz, max_len), V05_TOK_PAD, dtype=np.int64)
    mask = np.zeros((bsz, max_len), dtype=np.float32)
    for i, seq in enumerate(sequences):
        n = min(len(seq), max_len)
        ids[i, :n] = seq[:n]
        mask[i, :n] = 1.0
    return ids, mask

