"""Cascade grid model — mel trunk + context + per-slot heads."""

from __future__ import annotations

import torch
import torch.nn as nn

from .constants import (
    N_NOTE_CLASSES,
    N_SCROLL_BUCKETS,
    N_SECTIONS,
    N_STAGES,
    SLOTS_PER_CHUNK,
    STYLE_DIM,
)


class CascadeGridModel(nn.Module):
    """
    Chunk mel encoder + per-slot classifier heads.

    M2: stage embed, genre/section context, cascade condition (GT prior diff).
    v0.1: n_note_classes=3, use_cascade=False for Normal-only don/ka.
    """

    def __init__(
        self,
        *,
        n_mels: int = 80,
        mel_frames: int = 64,
        hidden: int = 512,
        n_slots: int = SLOTS_PER_CHUNK,
        n_note_classes: int = N_NOTE_CLASSES,
        use_context: bool = True,
        use_cascade: bool = True,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.mel_frames = mel_frames
        self.hidden = hidden
        self.n_note_classes = n_note_classes
        self.use_context = use_context
        self.use_cascade = use_cascade

        self.mel_conv = nn.Sequential(
            nn.Conv1d(n_mels, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.chunk_proj = nn.Linear(128, hidden)
        self.stage_embed = nn.Embedding(N_STAGES, hidden)

        if use_context:
            self.style_proj = nn.Linear(STYLE_DIM, hidden)
            self.section_embed = nn.Embedding(N_SECTIONS, hidden)
        if use_cascade:
            self.cond_type_embed = nn.Embedding(n_note_classes, 32)
            self.cond_mask_proj = nn.Linear(1, 16)

        slot_in = n_mels + 1 + 1 + 1
        if use_cascade:
            slot_in += 32 + 16
        self.slot_mlp = nn.Sequential(
            nn.Linear(hidden + slot_in, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )

        self.note_head = nn.Linear(hidden, n_note_classes)
        self.gogo_head = nn.Linear(hidden, 2)
        self.scroll_head = nn.Linear(hidden, N_SCROLL_BUCKETS)

    def _fill_defaults(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mel = batch["mel"]
        bsz = mel.shape[0]
        device = mel.device
        out = dict(batch)
        if "stage" not in out:
            out["stage"] = torch.zeros(bsz, device=device)
        if self.use_context:
            if "style_vec" not in out:
                out["style_vec"] = torch.zeros(bsz, STYLE_DIM, device=device)
            if "section_id" not in out:
                out["section_id"] = torch.zeros(bsz, dtype=torch.long, device=device)
        if self.use_cascade:
            if "condition_mask" not in out:
                out["condition_mask"] = torch.zeros(bsz, self.n_slots, device=device)
            if "condition_types" not in out:
                out["condition_types"] = torch.zeros(
                    bsz, self.n_slots, dtype=torch.long, device=device
                )
        return out

    def _chunk_ctx(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        trunk = self.chunk_proj(self.mel_conv(batch["mel"].transpose(1, 2)).squeeze(-1))
        h = trunk + self.stage_embed(batch["stage"].long())
        if self.use_context:
            h = h + self.style_proj(batch["style_vec"]) + self.section_embed(
                batch["section_id"].long()
            )
        return h

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = self._fill_defaults(batch)
        bsz = batch["mel"].shape[0]
        trunk = self._chunk_ctx(batch)

        slot_mel = batch["slot_mel"]
        slot_onset = batch["slot_onset"].unsqueeze(-1)
        beat_idx = batch["slot_beat_idx"].unsqueeze(-1)
        pos = batch["position_frac"].reshape(bsz, 1, 1).expand(bsz, self.n_slots, 1)

        parts: list[torch.Tensor] = [slot_mel, slot_onset, beat_idx, pos]
        if self.use_cascade:
            mask = batch["condition_mask"].unsqueeze(-1)
            parts.append(self.cond_type_embed(batch["condition_types"].long()))
            parts.append(self.cond_mask_proj(mask))

        slot_feats = torch.cat(parts, dim=-1)
        trunk_exp = trunk.unsqueeze(1).expand(-1, self.n_slots, -1)
        h = self.slot_mlp(torch.cat([trunk_exp, slot_feats], dim=-1))

        return {
            "note_logits": self.note_head(h),
            "gogo_logits": self.gogo_head(h),
            "scroll_logits": self.scroll_head(h),
        }


class SongContextGridModel(CascadeGridModel):
    """
    v0.3: past-chunk slot conditioning + GRU song state across chunks.

    Training: TBPTT sequences; inference: carry recurrent_out + past pred forward.
    """

    def __init__(
        self,
        *,
        recurrent_dim: int = 256,
        use_past_chunk: bool = True,
        use_recurrent: bool = True,
        **kwargs,
    ) -> None:
        kwargs.setdefault("use_cascade", False)
        super().__init__(**kwargs)
        self.recurrent_dim = recurrent_dim
        self.use_past_chunk = use_past_chunk
        self.use_recurrent = use_recurrent

        if use_past_chunk:
            self.past_type_embed = nn.Embedding(self.n_note_classes, 32)
            self.past_mask_proj = nn.Linear(1, 16)
            slot_in = 80 + 1 + 1 + 1 + 32 + 16
            if self.use_cascade:
                slot_in += 32 + 16
            self.slot_mlp = nn.Sequential(
                nn.Linear(self.hidden + slot_in, self.hidden),
                nn.ReLU(inplace=True),
                nn.Linear(self.hidden, self.hidden),
                nn.ReLU(inplace=True),
            )

        if use_recurrent:
            self.trunk_to_rec = nn.Linear(self.hidden, recurrent_dim)
            self.gru = nn.GRUCell(recurrent_dim, recurrent_dim)
            self.recurrent_proj = nn.Linear(recurrent_dim, self.hidden)

    def _fill_defaults(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = super()._fill_defaults(batch)
        bsz = batch["mel"].shape[0]
        device = batch["mel"].device
        if self.use_past_chunk:
            if "past_mask" not in out:
                out["past_mask"] = torch.zeros(bsz, self.n_slots, device=device)
            if "past_types" not in out:
                out["past_types"] = torch.zeros(
                    bsz, self.n_slots, dtype=torch.long, device=device
                )
        if self.use_recurrent and "recurrent_in" not in out:
            out["recurrent_in"] = torch.zeros(
                bsz, self.recurrent_dim, device=device
            )
        return out

    def _chunk_ctx(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h = super()._chunk_ctx(batch)
        if self.use_recurrent:
            rec_in = batch["recurrent_in"]
            rec_out = self.gru(self.trunk_to_rec(h), rec_in)
            batch["recurrent_out"] = rec_out
            h = h + self.recurrent_proj(rec_out)
        return h

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = self._fill_defaults(batch)
        bsz = batch["mel"].shape[0]
        trunk = self._chunk_ctx(batch)

        slot_mel = batch["slot_mel"]
        slot_onset = batch["slot_onset"].unsqueeze(-1)
        beat_idx = batch["slot_beat_idx"].unsqueeze(-1)
        pos = batch["position_frac"].reshape(bsz, 1, 1).expand(bsz, self.n_slots, 1)

        parts: list[torch.Tensor] = [slot_mel, slot_onset, beat_idx, pos]
        if self.use_cascade:
            mask = batch["condition_mask"].unsqueeze(-1)
            parts.append(self.cond_type_embed(batch["condition_types"].long()))
            parts.append(self.cond_mask_proj(mask))
        if self.use_past_chunk:
            pm = batch["past_mask"].unsqueeze(-1)
            parts.append(self.past_type_embed(batch["past_types"].long()))
            parts.append(self.past_mask_proj(pm))

        slot_feats = torch.cat(parts, dim=-1)
        trunk_exp = trunk.unsqueeze(1).expand(-1, self.n_slots, -1)
        h = self.slot_mlp(torch.cat([trunk_exp, slot_feats], dim=-1))

        out = {
            "note_logits": self.note_head(h),
            "gogo_logits": self.gogo_head(h),
            "scroll_logits": self.scroll_head(h),
        }
        if self.use_recurrent and "recurrent_out" in batch:
            out["recurrent_out"] = batch["recurrent_out"]
        return out

    def forward_sequence(
        self,
        batch: dict[str, torch.Tensor],
        *,
        note_weights: torch.Tensor,
        lambda_gogo: float = 0.0,
        lambda_scroll: float = 0.0,
        past_ss_prob: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Unroll over time dim T; batch tensors are (B, T, ...)."""
        from .loss import cascade_loss

        mel = batch["mel"]
        bsz, seq_len = mel.shape[0], mel.shape[1]
        device = mel.device
        h = torch.zeros(bsz, self.recurrent_dim, device=device)
        totals = {"loss": 0.0, "l_note": 0.0}
        keys = [
            k
            for k in batch
            if k not in ("recurrent_in", "recurrent_out") and batch[k].dim() >= 2
        ]

        total_loss = mel.new_zeros(())
        last_pred: torch.Tensor | None = None
        for t in range(seq_len):
            bt = {k: batch[k][:, t] for k in keys}
            bt["recurrent_in"] = h
            if past_ss_prob > 0.0 and t > 0 and last_pred is not None:
                replace = torch.rand(bsz, device=device) < past_ss_prob
                if replace.any():
                    idx = replace.nonzero(as_tuple=True)[0]
                    bt["past_types"] = bt["past_types"].clone()
                    bt["past_mask"] = bt["past_mask"].clone()
                    bt["past_types"][idx] = last_pred[idx]
                    bt["past_mask"][idx] = (last_pred[idx] != 0).float()

            step_out = self.forward(bt)
            loss_t, st = cascade_loss(
                step_out,
                bt,
                note_weights,
                lambda_gogo=lambda_gogo,
                lambda_scroll=lambda_scroll,
            )
            total_loss = total_loss + loss_t
            totals["loss"] += st["loss"]
            totals["l_note"] += st["l_note"]
            h = step_out["recurrent_out"]
            last_pred = step_out["note_logits"].argmax(dim=-1).detach()

        n = max(seq_len, 1)
        stats = {k: v / n for k, v in totals.items()}
        return total_loss / n, stats
