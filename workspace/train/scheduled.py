"""Scheduled sampling: replace GT prior-diff mask with model predictions."""

from __future__ import annotations

import torch

from .constants import NOTE_TO_IDX, SLOTS_PER_CHUNK


def apply_scheduled_sampling(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    prob: float,
) -> dict[str, torch.Tensor]:
    """With prob, replace condition_mask/types using prior-stage predictions."""
    if prob <= 0.0 or not model.training:
        return batch

    stage = batch["stage"]
    device = stage.device
    bsz = stage.shape[0]
    ss_rows = (stage > 0) & (torch.rand(bsz, device=device) < prob)
    if not ss_rows.any():
        return batch

    out_batch = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}

    with torch.no_grad():
        for target_stage in (1, 2, 3):
            prior_stage = target_stage - 1
            rows = ss_rows & (stage == target_stage)
            if not rows.any():
                continue
            sub = {k: v[rows] for k, v in batch.items()}
            n = sub["stage"].shape[0]
            fwd = dict(sub)
            fwd["stage"] = torch.full((n,), prior_stage, device=device, dtype=torch.long)
            pred = model(fwd)["note_logits"].argmax(dim=-1)
            rest = NOTE_TO_IDX["REST"]
            out_batch["condition_mask"][rows] = (pred != rest).float()
            out_batch["condition_types"][rows] = pred

    return out_batch
