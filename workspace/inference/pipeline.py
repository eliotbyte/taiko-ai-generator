"""End-to-end chart inference from audio."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from chart_parser import BpmSegment, bpm_timeline_from_file
from preprocess.offset_predict import predict_offset
from preprocess.beat_this_feats import estimate_bpm_from_beats
from train.constants import (
    NOTE_TO_IDX,
    N_NOTE_CLASSES,
    PRIOR_STAGE,
    SLOTS_PER_CHUNK,
    STAGE_TO_IDX,
    STAGES,
    SUBDIV_PER_BEAT,
)
from train.features import (
    compute_mel_and_onset,
    extract_chunk_mel,
    load_padded_audio,
    sample_at_time,
)
from train.grid import GridSlot, iter_chunks, synth_chart_beats, to_padded
from train.model import CascadeGridModel
from train.v01_labels import V01_TO_FULL

from .beats import beats_to_bpm_segments, detect_beats, estimate_duration_chart
from .context_infer import (
    compute_audio_context,
    section_id_for_chunk,
    style_vec_for_window,
)
from .tja_export import export_tja

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = _ROOT / "workspace" / "train" / "outputs" / "m3" / "m3_cascade.pt"
MEL_FRAMES = 64


@dataclass
class InferenceResult:
    offset_sec: float
    bpm: float
    segments: list[BpmSegment]
    beat_backend: str = ""
    stage_slots: dict[str, list[GridSlot]] = field(default_factory=dict)
    duration_chart_sec: float = 0.0


class ChartInference:
    def __init__(
        self,
        ckpt_path: Path | None = DEFAULT_CKPT,
        *,
        model: CascadeGridModel | None = None,
        device: str = "auto",
        use_genre: bool = True,
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.use_genre = use_genre

        if model is not None:
            self.model = model
        else:
            if ckpt_path is None:
                raise ValueError("ckpt_path or model required")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            meta = ckpt.get("n_note_classes", N_NOTE_CLASSES)
            use_cascade = ckpt.get("use_cascade", meta == N_NOTE_CLASSES)
            self.model = CascadeGridModel(
                n_note_classes=int(meta),
                use_cascade=bool(use_cascade),
            )
            self.model.load_state_dict(ckpt["model"], strict=False)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_model(
        cls,
        model: CascadeGridModel,
        *,
        device: str = "auto",
        use_genre: bool = True,
    ) -> ChartInference:
        return cls(None, model=model, device=device, use_genre=use_genre)

    @torch.no_grad()
    def _predict_chunk(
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
        condition_mask: np.ndarray,
        condition_types: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = {
            "mel": torch.from_numpy(mel).unsqueeze(0).to(self.device),
            "slot_mel": torch.from_numpy(slot_mel).unsqueeze(0).to(self.device),
            "slot_onset": torch.from_numpy(slot_onset).unsqueeze(0).to(self.device),
            "slot_beat_idx": torch.from_numpy(slot_beat_idx).unsqueeze(0).to(self.device),
            "position_frac": torch.tensor([position_frac], dtype=torch.float32, device=self.device),
            "style_vec": torch.from_numpy(style_vec).unsqueeze(0).to(self.device),
            "section_id": torch.tensor([section_id], dtype=torch.long, device=self.device),
            "stage": torch.tensor([STAGE_TO_IDX[stage]], dtype=torch.long, device=self.device),
            "condition_mask": torch.from_numpy(condition_mask).unsqueeze(0).to(self.device),
            "condition_types": torch.from_numpy(condition_types).unsqueeze(0).to(self.device),
        }
        out = self.model(batch)
        note = out["note_logits"].argmax(dim=-1).cpu().numpy()[0]
        if self.model.n_note_classes == 3:
            note = V01_TO_FULL[note]
        gogo = out["gogo_logits"].argmax(dim=-1).cpu().numpy()[0]
        scroll = out["scroll_logits"].argmax(dim=-1).cpu().numpy()[0]
        return note, gogo, scroll

    def _infer_stages(self) -> tuple[str, ...]:
        if getattr(self.model, "n_note_classes", N_NOTE_CLASSES) == 3:
            return ("Normal",)
        return STAGES

    def run(
        self,
        audio_path: Path,
        *,
        offset_sec: float | None = None,
        offset_method: str = "heuristic",
        gt_tja: Path | None = None,
        title: str | None = None,
    ) -> InferenceResult:
        audio_path = Path(audio_path)
        if offset_sec is None:
            offset_sec = predict_offset(audio_path, method=offset_method, device=str(self.device))

        y, sr = load_padded_audio(audio_path, offset_sec)
        duration_chart = estimate_duration_chart(len(y) / sr, offset_sec)

        beat_backend = "gt_tja"
        if gt_tja is not None:
            segments = bpm_timeline_from_file(gt_tja)
            bpm = float(segments[0].bpm)
        else:
            beats_padded, beat_backend = detect_beats(
                y, sr, device=str(self.device)
            )
            segments = beats_to_bpm_segments(
                beats_padded, offset_sec, duration_chart
            )
            bpm = (
                float(segments[0].bpm)
                if segments
                else estimate_bpm_from_beats(beats_padded)
            )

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
                scroll_bucket=3,  # 1.0
            )
            for t in base_times
        ]
        chunks = iter_chunks(base_slots, duration_sec=duration_chart)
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

            chunk_note_preds: dict[str, np.ndarray] = {}
            chunk_gogo_preds: dict[str, np.ndarray] = {}
            chunk_scroll_preds: dict[str, np.ndarray] = {}

            for stage in infer_stages:
                prior = PRIOR_STAGE[stage]
                if prior is None or not self.model.use_cascade:
                    cond_mask = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
                    cond_types = np.zeros(SLOTS_PER_CHUNK, dtype=np.int64)
                else:
                    prior_note = chunk_note_preds[prior]
                    cond_mask = (prior_note != NOTE_TO_IDX["REST"]).astype(np.float32)
                    cond_types = prior_note.astype(np.int64)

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
                chunk_note_preds[stage] = note
                chunk_gogo_preds[stage] = gogo
                chunk_scroll_preds[stage] = scroll
                stage_preds[stage].append(note.tolist())
                stage_gogo[stage].append(gogo.tolist())
                stage_scroll[stage].append(scroll.tolist())

        stage_slots: dict[str, list[GridSlot]] = {}
        for stage in infer_stages:
            flat_note: list[int] = []
            flat_gogo: list[int] = []
            flat_scroll: list[int] = []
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

    def export(
        self,
        result: InferenceResult,
        out_path: Path,
        *,
        title: str,
        wave_name: str,
        subtitle: str = "",
    ) -> Path:
        export_tja(
            Path(out_path),
            title=title,
            wave_name=wave_name,
            offset_sec=result.offset_sec,
            bpm=result.bpm,
            stage_slots=result.stage_slots,
            bpm_segments=result.segments,
            subtitle=subtitle,
        )
        return Path(out_path)
