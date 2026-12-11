"""v0.9 Normal-only event codec: GAP + DON/KA, never REST tokens."""
from __future__ import annotations
import numpy as np

V09_TOK_PAD, V09_TOK_BOS, V09_TOK_EOS, V09_TOK_DON, V09_TOK_KA = range(5)
V09_TOK_GAP_BASE = 5
V09_MAX_GAP = 64
V09_VOCAB_SIZE = V09_TOK_GAP_BASE + V09_MAX_GAP

def labels_to_event_tokens(labels: np.ndarray, *, max_seq_len: int = 2048) -> np.ndarray:
    tokens = [V09_TOK_BOS]
    prev = -1
    for slot, label in enumerate(np.asarray(labels, dtype=np.int64)):
        if label not in (1, 2):
            continue
        rests = slot - prev - 1
        while rests >= V09_MAX_GAP:
            tokens.append(V09_TOK_GAP_BASE + V09_MAX_GAP - 1)
            rests -= V09_MAX_GAP
        tokens.extend((V09_TOK_GAP_BASE + rests, V09_TOK_DON if label == 1 else V09_TOK_KA))
        prev = slot
        if len(tokens) >= max_seq_len - 1:
            break
    tokens.append(V09_TOK_EOS)
    return np.asarray(tokens[:max_seq_len], dtype=np.int64)

def event_tokens_to_labels(tokens: np.ndarray | list[int], n_slots: int) -> np.ndarray:
    out = np.zeros(n_slots, dtype=np.int64)
    cursor = -1
    for token in np.asarray(tokens, dtype=np.int64).tolist():
        if token in (V09_TOK_PAD, V09_TOK_BOS):
            continue
        if token == V09_TOK_EOS:
            break
        if V09_TOK_GAP_BASE <= token < V09_VOCAB_SIZE:
            cursor += token - V09_TOK_GAP_BASE + 1
        elif token in (V09_TOK_DON, V09_TOK_KA) and 0 <= cursor < n_slots:
            out[cursor] = 1 if token == V09_TOK_DON else 2
    return out
