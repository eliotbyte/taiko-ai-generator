"""v0.2 pair sampling: mode A (scratch) + mode B (ref R → target D)."""

from __future__ import annotations

import torch

from .constants import N_STAGES, STAGES

# 4 unconditional targets + 12 ordered (R, D) pairs, R != D
NUM_MODE_A = N_STAGES
ORDERED_PAIRS: list[tuple[int, int]] = [
    (r, d) for r in range(N_STAGES) for d in range(N_STAGES) if r != d
]
V02_VARIANTS = NUM_MODE_A + len(ORDERED_PAIRS)  # 16


def decode_variant(variant: int) -> tuple[bool, int, int]:
    """Return (mode_a, ref_stage_idx, tgt_stage_idx). ref=-1 for mode A."""
    if variant < 0 or variant >= V02_VARIANTS:
        raise ValueError(f"variant {variant} not in [0, {V02_VARIANTS})")
    if variant < NUM_MODE_A:
        return True, -1, variant
    ref, tgt = ORDERED_PAIRS[variant - NUM_MODE_A]
    return False, ref, tgt


def pair_name(ref: int, tgt: int) -> str:
    if ref < 0:
        return f"scratch→{STAGES[tgt]}"
    return f"{STAGES[ref]}→{STAGES[tgt]}"


def ref_condition_from_v01_labels(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """labels: (S,) int64 REST=0 DON=1 KA=2."""
    mask = (labels != 0).to(torch.float32)
    types = labels.clone()
    return mask, types


def apply_ref_dropout(
    mask: torch.Tensor,
    types: torch.Tensor,
    *,
    mode_b: torch.Tensor,
    p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero reference on mode-B rows with prob p (per-row)."""
    if p <= 0.0:
        return mask, types
    drop = mode_b & (torch.rand(mask.shape[0], device=mask.device) < p)
    if not drop.any():
        return mask, types
    mask = mask.clone()
    types = types.clone()
    mask[drop] = 0.0
    types[drop] = 0
    return mask, types


@torch.no_grad()
def scheduled_ref_from_model(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    ss_prob: float,
) -> dict[str, torch.Tensor]:
    """
    Mode B only: with prob ss_prob replace GT ref with model(audio, stage=R, no ref).
    Detached; does not backprop through reference pass.
    """
    if ss_prob <= 0.0:
        return batch
    ref_stage = batch["ref_stage"]
    mode_b = ref_stage >= 0
    if not mode_b.any():
        return batch

    replace = mode_b & (torch.rand(ref_stage.shape[0], device=ref_stage.device) < ss_prob)
    if not replace.any():
        return batch

    idx = replace.nonzero(as_tuple=True)[0]
    sub = {k: v[idx] for k, v in batch.items()}
    sub["stage"] = ref_stage[idx]
    sub["condition_mask"] = torch.zeros_like(sub["condition_mask"])
    sub["condition_types"] = torch.zeros_like(sub["condition_types"])

    pred = model(sub)["note_logits"].argmax(dim=-1).detach()
    mask = (pred != 0).to(torch.float32)

    out_mask = batch["condition_mask"].clone()
    out_types = batch["condition_types"].clone()
    out_mask[idx] = mask
    out_types[idx] = pred
    batch = dict(batch)
    batch["condition_mask"] = out_mask
    batch["condition_types"] = out_types
    return batch
