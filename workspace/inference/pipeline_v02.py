"""v0.2 inference: configurable ref→target chains (not fixed PRIOR_STAGE)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from train.constants import NOTE_TO_IDX, N_NOTE_CLASSES, SLOTS_PER_CHUNK, STAGES
from train.v01_labels import FULL_TO_V01

from .pipeline import ChartInference, InferenceResult

CHAIN_REVERSE = ("Oni", "Normal", "Easy")
CHAIN_FORWARD = STAGES
CHAIN_SINGLE_NORMAL = ("Normal",)


def _prior_to_condition(prior_note: np.ndarray, n_note_classes: int) -> tuple[np.ndarray, np.ndarray]:
    if n_note_classes == 3:
        v01 = FULL_TO_V01[prior_note.astype(np.int64, copy=False)]
        mask = (v01 != 0).astype(np.float32)
        return mask, v01.astype(np.int64)
    mask = (prior_note != NOTE_TO_IDX["REST"]).astype(np.float32)
    return mask, prior_note.astype(np.int64)


class ChartTransformInference(ChartInference):
    """Same chunk loop as ChartInference.run, but stage order is explicit."""

    @staticmethod
    def chain_from_preset(name: str) -> tuple[str, ...]:
        presets = {
            "reverse": CHAIN_REVERSE,
            "forward": CHAIN_FORWARD,
            "single_normal": CHAIN_SINGLE_NORMAL,
        }
        if name not in presets:
            raise KeyError(f"unknown chain preset {name!r}; have {list(presets)}")
        return presets[name]

    def run_chain(
        self,
        audio_path: Path,
        stage_chain: tuple[str, ...],
        **run_kw,
    ) -> InferenceResult:
        """Full song; each stage uses previous in chain as reference (v0.2 mode B)."""
        if not stage_chain:
            raise ValueError("stage_chain must be non-empty")
        if not self.model.use_cascade and len(stage_chain) > 1:
            raise ValueError("model.use_cascade=False; chain must be single stage")
        return self._run_with_chain(Path(audio_path), stage_chain, run_kw)

    def _run_with_chain(
        self,
        audio_path: Path,
        stage_chain: tuple[str, ...],
        run_kw: dict,
    ) -> InferenceResult:
        """Full inference with explicit stage chain."""
        from train.features import (
            compute_mel_and_onset,
            extract_chunk_mel,
            load_padded_audio,
            sample_at_time,
        )
        from train.grid import GridSlot, iter_chunks, synth_chart_beats, to_padded
        from chart_parser import bpm_timeline_from_file
        from preprocess.offset_predict import predict_offset
        from preprocess.beat_this_feats import estimate_bpm_from_beats

        from .beats import beats_to_bpm_segments, detect_beats, estimate_duration_chart
        from .context_infer import compute_audio_context, section_id_for_chunk, style_vec_for_window

        offset_sec = run_kw.get("offset_sec")
        if offset_sec is None:
            offset_sec = predict_offset(audio_path, method=run_kw.get("offset_method", "heuristic"), device=str(self.device))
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
        chunks = iter_chunks(base_slots, duration_sec=duration_chart)
        n_cls = getattr(self.model, "n_note_classes", N_NOTE_CLASSES)

        stage_preds: dict[str, list[list[int]]] = {s: [] for s in stage_chain}
        stage_gogo: dict[str, list[list[int]]] = {s: [] for s in stage_chain}
        stage_scroll: dict[str, list[list[int]]] = {s: [] for s in stage_chain}

        for ch in chunks:
            pad_end = ch.padded_t_end + (60.0 / bpm)
            chunk_mel = extract_chunk_mel(mel, mel_times, ch.padded_t_start, pad_end)
            if chunk_mel.shape[0] < 64:
                pad = np.zeros((64 - chunk_mel.shape[0], chunk_mel.shape[1]), dtype=np.float32)
                chunk_mel = np.concatenate([chunk_mel, pad], axis=0)
            else:
                chunk_mel = chunk_mel[:64]

            slot_mel = np.zeros((SLOTS_PER_CHUNK, mel.shape[0]), dtype=np.float32)
            slot_onset = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
            chart_times = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
            for si, slot in enumerate(ch.slots):
                sm, so = sample_at_time(mel, mel_times, oenv, oenv_times, slot.padded_time)
                slot_mel[si] = sm
                slot_onset[si] = so
                chart_times[si] = slot.chart_time

            beat_idx = np.arange(SLOTS_PER_CHUNK, dtype=np.float32) / SLOTS_PER_CHUNK
            audio_t0 = float(chart_times[0]) - offset_sec
            audio_t1 = float(chart_times[-1]) - offset_sec
            if genre_scores is not None and genre_times is not None:
                style = style_vec_for_window(genre_scores, genre_times, audio_t0, audio_t1)
            else:
                style = np.zeros(32, dtype=np.float32)
            section_id = section_id_for_chunk(section_meta, ch.chunk_idx)

            chunk_note: dict[str, np.ndarray] = {}
            for stage in stage_chain:
                prior_name = None
                idx = stage_chain.index(stage)
                if idx > 0:
                    prior_name = stage_chain[idx - 1]
                if prior_name is None:
                    cond_mask = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
                    cond_types = np.zeros(SLOTS_PER_CHUNK, dtype=np.int64)
                else:
                    cond_mask, cond_types = _prior_to_condition(chunk_note[prior_name], n_cls)

                note, gogo, scroll = self._predict_chunk(
                    mel=chunk_mel,
                    slot_mel=slot_mel,
                    slot_onset=slot_onset,
                    slot_beat_idx=beat_idx,
                    position_frac=ch.position_frac,
                    style_vec=style,
                    section_id=section_id,
                    stage=stage,
                    condition_mask=cond_mask,
                    condition_types=cond_types,
                )
                chunk_note[stage] = note
                stage_preds[stage].append(note.tolist())
                stage_gogo[stage].append(gogo.tolist())
                stage_scroll[stage].append(scroll.tolist())

        stage_slots: dict[str, list] = {}
        for stage in stage_chain:
            flat_note: list[int] = []
            flat_gogo: list[int] = []
            flat_scroll: list[int] = []
            for notes, gogos, scrolls in zip(stage_preds[stage], stage_gogo[stage], stage_scroll[stage]):
                flat_note.extend(notes)
                flat_gogo.extend(gogos)
                flat_scroll.extend(scrolls)
            slots = []
            for i, t in enumerate(base_times[: len(flat_note)]):
                slots.append(
                    GridSlot(
                        chart_time=t,
                        padded_time=to_padded(t, offset_sec),
                        note_idx=int(flat_note[i]),
                        gogo=int(flat_gogo[i]),
                        scroll_bucket=int(flat_scroll[i]),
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
