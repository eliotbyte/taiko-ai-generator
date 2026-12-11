"""v0.3 full-song inference: GRU state + past-chunk conditioning + overlap stitch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from train.constants import (
    CHUNK_STRIDE_BEATS,
    NOTE_TO_IDX,
    N_NOTE_CLASSES,
    OVERLAP_SLOTS,
    RECURRENT_HIDDEN,
    SLOTS_PER_CHUNK,
    STAGE_TO_IDX,
    SUBDIV_PER_BEAT,
)
from train.grid import GridSlot, iter_chunks, stitch_overlap_predictions, to_padded
from train.model import SongContextGridModel
from train.v01_labels import FULL_TO_V01, V01_TO_FULL

from .pipeline import ChartInference, InferenceResult, MEL_FRAMES


def _labels_to_past_condition(
    labels_v01: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mask = (labels_v01 != 0).astype(np.float32)
    return mask, labels_v01.astype(np.int64)


class ContextChartInference(ChartInference):
    """Carries recurrent hidden state and previous-chunk predictions across the song."""

    def __init__(self, *args, use_overlap: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.use_overlap = use_overlap
        if not isinstance(self.model, SongContextGridModel):
            raise TypeError("ContextChartInference requires SongContextGridModel")

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        *,
        device: str = "auto",
        use_overlap: bool = True,
    ) -> ContextChartInference:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = SongContextGridModel(
            n_note_classes=int(ckpt.get("n_note_classes", 3)),
            use_cascade=bool(ckpt.get("use_cascade", False)),
            use_past_chunk=bool(ckpt.get("use_past_chunk", True)),
            use_recurrent=bool(ckpt.get("use_recurrent", True)),
            recurrent_dim=int(ckpt.get("recurrent_dim", RECURRENT_HIDDEN)),
        )
        model.load_state_dict(ckpt["model"], strict=False)
        model.to(dev)
        model.eval()
        return cls(None, model=model, device=device, use_overlap=use_overlap)

    @torch.no_grad()
    def _predict_chunk_context(
        self,
        *,
        mel: np.ndarray,
        slot_mel: np.ndarray,
        slot_onset: np.ndarray,
        slot_beat_idx: np.ndarray,
        position_frac: float,
        style_vec: np.ndarray,
        section_id: int,
        stage: str,
        past_mask: np.ndarray,
        past_types: np.ndarray,
        recurrent_in: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
        batch = {
            "mel": torch.from_numpy(mel).unsqueeze(0).to(self.device),
            "slot_mel": torch.from_numpy(slot_mel).unsqueeze(0).to(self.device),
            "slot_onset": torch.from_numpy(slot_onset).unsqueeze(0).to(self.device),
            "slot_beat_idx": torch.from_numpy(slot_beat_idx).unsqueeze(0).to(self.device),
            "position_frac": torch.tensor([position_frac], dtype=torch.float32, device=self.device),
            "style_vec": torch.from_numpy(style_vec).unsqueeze(0).to(self.device),
            "section_id": torch.tensor([section_id], dtype=torch.long, device=self.device),
            "stage": torch.tensor([STAGE_TO_IDX[stage]], dtype=torch.long, device=self.device),
            "condition_mask": torch.zeros(1, SLOTS_PER_CHUNK, device=self.device),
            "condition_types": torch.zeros(1, SLOTS_PER_CHUNK, dtype=torch.long, device=self.device),
            "past_mask": torch.from_numpy(past_mask).unsqueeze(0).to(self.device),
            "past_types": torch.from_numpy(past_types).unsqueeze(0).to(self.device),
            "recurrent_in": recurrent_in,
        }
        out = self.model(batch)
        note = out["note_logits"].argmax(dim=-1).cpu().numpy()[0]
        if self.model.n_note_classes == 3:
            note = V01_TO_FULL[note]
        gogo = out["gogo_logits"].argmax(dim=-1).cpu().numpy()[0]
        scroll = out["scroll_logits"].argmax(dim=-1).cpu().numpy()[0]
        rec_out = out["recurrent_out"]
        return note, gogo, scroll, rec_out

    def run(self, audio_path: Path, **run_kw) -> InferenceResult:
        """Full song with context; overlap stitch when enabled."""
        from chart_parser import bpm_timeline_from_file
        from preprocess.offset_predict import predict_offset
        from preprocess.beat_this_feats import estimate_bpm_from_beats
        from train.features import (
            compute_mel_and_onset,
            extract_chunk_mel,
            load_padded_audio,
            sample_at_time,
        )
        from train.grid import synth_chart_beats

        from .beats import beats_to_bpm_segments, detect_beats, estimate_duration_chart
        from .context_infer import compute_audio_context, section_id_for_chunk, style_vec_for_window

        audio_path = Path(audio_path)
        offset_sec = run_kw.get("offset_sec")
        if offset_sec is None:
            offset_sec = predict_offset(
                audio_path,
                method=run_kw.get("offset_method", "heuristic"),
                device=str(self.device),
            )
        gt_tja = run_kw.get("gt_tja")

        y, sr = load_padded_audio(audio_path, offset_sec)
        duration_chart = estimate_duration_chart(len(y) / sr, offset_sec)

        if gt_tja is not None:
            segments = bpm_timeline_from_file(gt_tja)
            bpm = float(segments[0].bpm)
            beat_backend = "gt_tja"
        else:
            beats_padded, beat_backend = detect_beats(y, sr, device=str(self.device))
            segments = beats_to_bpm_segments(beats_padded, offset_sec, duration_chart)
            bpm = float(segments[0].bpm) if segments else estimate_bpm_from_beats(beats_padded)

        genre_scores, genre_times, section_meta = compute_audio_context(
            audio_path, offset_sec, bpm, use_genre=self.use_genre
        )

        mel, mel_times, oenv, oenv_times = compute_mel_and_onset(y, sr)
        base_times = synth_chart_beats(segments, duration_chart)
        base_slots = [
            GridSlot(
                chart_time=t,
                padded_time=to_padded(t, offset_sec),
                note_idx=NOTE_TO_IDX["REST"],
                gogo=0,
                scroll_bucket=3,
            )
            for t in base_times
        ]

        stride_slots = (
            CHUNK_STRIDE_BEATS * SUBDIV_PER_BEAT
            if self.use_overlap
            else SLOTS_PER_CHUNK
        )
        chunks = iter_chunks(
            base_slots,
            duration_sec=duration_chart,
            stride_slots=stride_slots,
        )
        if not chunks:
            return InferenceResult(
                offset_sec=offset_sec,
                bpm=bpm,
                segments=segments,
                duration_chart_sec=duration_chart,
            )

        infer_stages = self._infer_stages()
        stage_preds: dict[str, list[list[int]]] = {s: [] for s in infer_stages}
        stage_gogo: dict[str, list[list[int]]] = {s: [] for s in infer_stages}
        stage_scroll: dict[str, list[list[int]]] = {s: [] for s in infer_stages}

        ctx_model: SongContextGridModel = self.model  # type: ignore[assignment]
        rec_dim = ctx_model.recurrent_dim

        for stage in infer_stages:
            h = torch.zeros(1, rec_dim, device=self.device)
            past_v01 = np.zeros(SLOTS_PER_CHUNK, dtype=np.int64)
            past_mask, past_types = _labels_to_past_condition(past_v01)

            for ch in chunks:
                pad_end = ch.padded_t_end + (60.0 / bpm)
                chunk_mel = extract_chunk_mel(mel, mel_times, ch.padded_t_start, pad_end)
                if chunk_mel.shape[0] < MEL_FRAMES:
                    pad = np.zeros(
                        (MEL_FRAMES - chunk_mel.shape[0], chunk_mel.shape[1]),
                        dtype=np.float32,
                    )
                    chunk_mel = np.concatenate([chunk_mel, pad], axis=0)
                else:
                    chunk_mel = chunk_mel[:MEL_FRAMES]

                slot_mel = np.zeros((SLOTS_PER_CHUNK, mel.shape[0]), dtype=np.float32)
                slot_onset = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
                chart_times = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
                for si, slot in enumerate(ch.slots):
                    sm, so = sample_at_time(
                        mel, mel_times, oenv, oenv_times, slot.padded_time
                    )
                    slot_mel[si] = sm
                    slot_onset[si] = so
                    chart_times[si] = slot.chart_time

                beat_idx = np.arange(SLOTS_PER_CHUNK, dtype=np.float32) / SLOTS_PER_CHUNK
                audio_t0 = float(chart_times[0]) - offset_sec
                audio_t1 = float(chart_times[-1]) - offset_sec
                if genre_scores is not None and genre_times is not None:
                    style = style_vec_for_window(
                        genre_scores, genre_times, audio_t0, audio_t1
                    )
                else:
                    style = np.zeros(32, dtype=np.float32)
                section_id = section_id_for_chunk(section_meta, ch.chunk_idx)

                note, gogo, scroll, h = self._predict_chunk_context(
                    mel=chunk_mel,
                    slot_mel=slot_mel,
                    slot_onset=slot_onset,
                    slot_beat_idx=beat_idx,
                    position_frac=ch.position_frac,
                    style_vec=style,
                    section_id=section_id,
                    stage=stage,
                    past_mask=past_mask,
                    past_types=past_types,
                    recurrent_in=h,
                )
                stage_preds[stage].append(note.tolist())
                stage_gogo[stage].append(gogo.tolist())
                stage_scroll[stage].append(scroll.tolist())

                if self.model.n_note_classes == 3:
                    past_v01 = FULL_TO_V01[note.astype(np.int64, copy=False)]
                else:
                    past_v01 = np.where(
                        note == NOTE_TO_IDX["REST"], 0, note
                    ).astype(np.int64)
                past_mask, past_types = _labels_to_past_condition(past_v01)

        stage_slots: dict[str, list[GridSlot]] = {}
        for stage in infer_stages:
            if self.use_overlap:
                flat_note = stitch_overlap_predictions(
                    stage_preds[stage], overlap_slots=OVERLAP_SLOTS
                )
                flat_gogo: list[int] = []
                flat_scroll: list[int] = []
                for i, (gogos, scrolls) in enumerate(
                    zip(stage_gogo[stage], stage_scroll[stage])
                ):
                    if i == 0:
                        flat_gogo.extend(gogos)
                        flat_scroll.extend(scrolls)
                    else:
                        flat_gogo.extend(gogos[OVERLAP_SLOTS:])
                        flat_scroll.extend(scrolls[OVERLAP_SLOTS:])
            else:
                flat_note = []
                flat_gogo = []
                flat_scroll = []
                for notes, gogos, scrolls in zip(
                    stage_preds[stage], stage_gogo[stage], stage_scroll[stage]
                ):
                    flat_note.extend(notes)
                    flat_gogo.extend(gogos)
                    flat_scroll.extend(scrolls)

            slots: list[GridSlot] = []
            for i, t in enumerate(base_times[: len(flat_note)]):
                slots.append(
                    GridSlot(
                        chart_time=t,
                        padded_time=to_padded(t, offset_sec),
                        note_idx=int(flat_note[i]),
                        gogo=int(flat_gogo[i]) if i < len(flat_gogo) else 0,
                        scroll_bucket=int(flat_scroll[i]) if i < len(flat_scroll) else 3,
                    )
                )
            stage_slots[stage] = slots

        return InferenceResult(
            offset_sec=offset_sec,
            bpm=bpm,
            segments=segments,
            beat_backend=beat_backend,
            stage_slots=stage_slots,
            duration_chart_sec=duration_chart,
        )
