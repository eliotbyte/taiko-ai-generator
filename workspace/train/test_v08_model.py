"""Unit tests for v0.8 split-head loss and decode."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_WS = Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.v08_model import (  # noqa: E402
    V08_TOK_DON,
    V08_TOK_KA,
    V08_TOK_REST,
    V08SlotARModel,
    decode_v08_logits,
    v08_loss,
)


def test_type_loss_only_on_gt_hits():
    """Type CE applies only where GT is DON/KA, not on REST slots."""
    b, t = 1, 8
    onset = torch.zeros(b, t, 1)
    type_logits = torch.zeros(b, t, 2)
    # GT: REST everywhere
    targets = torch.zeros(b, t, dtype=torch.long)
    mask = torch.ones(b, t)

    loss_rest = v08_loss(onset, type_logits, targets, mask)

    # GT: one KA hit at slot 3
    targets_hit = targets.clone()
    targets_hit[0, 3] = V08_TOK_KA
    type_logits_hit = type_logits.clone()
    type_logits_hit[0, 3, 1] = 5.0  # wrong: predicts DON
    loss_hit = v08_loss(onset, type_logits_hit, targets_hit, mask)

    assert loss_hit.item() > loss_rest.item()


def test_ka_mass_penalty_increases_when_ka_underpredicted():
    """Batch Ka mass penalty rises when predicted Ka << GT Ka."""
    b, t = 1, 16
    mask = torch.ones(b, t)
    targets = torch.zeros(b, t, dtype=torch.long)
    targets[0, 1] = V08_TOK_KA
    targets[0, 5] = V08_TOK_KA
    targets[0, 9] = V08_TOK_KA
    targets[0, 13] = V08_TOK_KA

    onset = torch.full((b, t, 1), 3.0)  # high hit prob everywhere
    type_don = torch.zeros(b, t, 2)
    type_don[..., 0] = 5.0
    type_ka = type_don.clone()
    type_ka[..., 1] = 5.0

    loss_don = v08_loss(onset, type_don, targets, mask, ka_mass_weight=1.0)
    loss_ka = v08_loss(onset, type_ka, targets, mask, ka_mass_weight=1.0)

    assert loss_don.item() > loss_ka.item()


def test_decode_can_emit_ka_and_irregular_pattern():
    """Threshold decode emits Ka and non-metronome occupancy."""
    t = 16
    onset = torch.full((1, t, 1), -2.0)
    type_logits = torch.zeros(1, t, 2)
    # hits at 0,2,5,7,10,13 with mixed types
    for i in (0, 2, 5, 7, 10, 13):
        onset[0, i, 0] = 3.0
    for i in (2, 7, 13):
        type_logits[0, i, 1] = 4.0  # Ka
    for i in (0, 5, 10):
        type_logits[0, i, 0] = 4.0  # Don

    out = decode_v08_logits(onset, type_logits, hit_threshold=0.45)[0]
    sig = "".join("1" if x == V08_TOK_DON else "2" if x == V08_TOK_KA else "0" for x in out.tolist())

    assert V08_TOK_KA in out.tolist()
    assert sig != "1000100010001000"


def test_decode_seed_is_repeatable_and_can_sample_both_types():
    """Temperature sampling is deterministic with a seed and is not argmax-only."""
    onset = torch.full((1, 8, 1), 5.0)
    type_logits = torch.zeros(1, 8, 2)

    first = decode_v08_logits(
        onset,
        type_logits,
        type_temperature=0.85,
        seed=7,
    )
    second = decode_v08_logits(
        onset,
        type_logits,
        type_temperature=0.85,
        seed=7,
    )

    assert torch.equal(first, second)
    assert set(first[0].tolist()) == {V08_TOK_DON, V08_TOK_KA}


def test_decode_limits_consecutive_equal_hit_types():
    """A saturated Don prediction cannot yield a third consecutive Don hit."""
    onset = torch.full((1, 6, 1), 5.0)
    type_logits = torch.tensor([[[8.0, 0.0]]]).expand(1, 6, 2).clone()

    out = decode_v08_logits(
        onset,
        type_logits,
        max_same_hit_run=2,
        seed=1,
    )[0].tolist()

    assert all(not (out[i] == out[i - 1] == out[i - 2]) for i in range(2, len(out)))


def test_generate_applies_same_type_run_guard_to_feedback_tokens():
    """The AR feedback path also prevents a third identical hit type."""
    model = V08SlotARModel(d_model=16, n_heads=4, n_layers=1, n_mels=2, max_slots=8)
    model.eval()
    with torch.no_grad():
        model.onset_head.weight.zero_()
        model.onset_head.bias.fill_(10.0)
        model.type_head.weight.zero_()
        model.type_head.bias.copy_(torch.tensor([8.0, 0.0]))

    out = model.generate(
        slot_mel=torch.zeros(1, 4, 2),
        slot_onset=torch.zeros(1, 4),
        slot_beat_idx=torch.zeros(1, 4),
        audio_mask=torch.ones(1, 4),
        difficulty=torch.tensor([0.5]),
        max_steps=4,
        max_same_hit_run=2,
        seed=1,
    )[0].tolist()

    assert all(not (out[i] == out[i - 1] == out[i - 2]) for i in range(2, len(out)))


if __name__ == "__main__":
    test_type_loss_only_on_gt_hits()
    test_ka_mass_penalty_increases_when_ka_underpredicted()
    test_decode_can_emit_ka_and_irregular_pattern()
    test_decode_seed_is_repeatable_and_can_sample_both_types()
    test_decode_limits_consecutive_equal_hit_types()
    test_generate_applies_same_type_run_guard_to_feedback_tokens()
    print("all v08 tests passed")
