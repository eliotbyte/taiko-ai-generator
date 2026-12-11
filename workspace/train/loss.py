"""Training losses for cascade chart model."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cascade_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    note_weights: torch.Tensor,
    *,
    lambda_gogo: float = 0.5,
    lambda_scroll: float = 0.3,
) -> tuple[torch.Tensor, dict[str, float]]:
    note_logits = out["note_logits"].reshape(-1, out["note_logits"].shape[-1])
    gogo_logits = out["gogo_logits"].reshape(-1, 2)
    scroll_logits = out["scroll_logits"].reshape(-1, out["scroll_logits"].shape[-1])

    note_y = batch["note_labels"].reshape(-1)
    gogo_y = batch["gogo_labels"].reshape(-1)
    scroll_y = batch["scroll_labels"].reshape(-1)

    l_note = F.cross_entropy(note_logits, note_y, weight=note_weights)
    l_gogo = F.cross_entropy(gogo_logits, gogo_y)
    l_scroll = F.cross_entropy(scroll_logits, scroll_y)
    total = l_note + lambda_gogo * l_gogo + lambda_scroll * l_scroll

    stats = {
        "loss": float(total.item()),
        "l_note": float(l_note.item()),
        "l_gogo": float(l_gogo.item()),
        "l_scroll": float(l_scroll.item()),
    }
    return total, stats
