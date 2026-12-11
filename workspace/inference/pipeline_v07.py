"""v0.7 AR inference: per-slot REST/DON/KA decode with difficulty conditioning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from train.constants import V01_STAGE, V04_MAX_AUDIO_SLOTS
from train.grid import GridSlot, synth_chart_beats, to_padded
from train.v01_labels import V01_TO_FULL
from train.v07_model import V07SlotARModel

from .pipeline import ChartInference, InferenceResult


class V07SlotARChartInference(ChartInference):
    """Full-song causal decode: one REST/DON/KA label per grid slot."""

    def __init__(self, *args, difficulty: float = 0.5, **kwargs) -> None:
        self._difficulty = float(difficulty)
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, V07SlotARModel):
            raise TypeError("V07SlotARChartInference requires V07SlotARModel")

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        *,
        device: str = "auto",
        difficulty: float = 0.5,
    ) -> "V07SlotARChartInference":
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = V07SlotARModel(
            vocab_size=int(ckpt.get("vocab_size", 3)),
            max_slots=int(ckpt.get("max_audio_slots", V04_MAX_AUDIO_SLOTS)),
        )
        model.load_state_dict(ckpt["model"], strict=False)
        model.to(torch.device(device))
        model.eval()
        return cls(None, model=model, device=device, difficulty=difficulty)

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        device: str = "auto",
        difficulty: float = 0.5,
    ) -> "V07SlotARChartInference":
        return cls(None, model=model, device=device, difficulty=difficulty)

    def _infer_stages(self) -> tuple[str, ...]:
        return (V01_STAGE,)

    def run(self, audio_path: Path, **run_kw) -> InferenceResult:
        from chart_parser import bpm_timeline_from_file
        from preprocess.offset_predict import predict_offset
        from preprocess.beat_this_feats import estimate_bpm_from_beats
        from train.features import compute_mel_and_onset, load_padded_audio, sample_at_time

        from .beats import beats_to_bpm_segments, detect_beats, estimate_duration_chart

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

        mel, mel_times, oenv, oenv_times = compute_mel_and_onset(y, sr)
        base_times = synth_chart_beats(segments, duration_chart)
        n_slots = min(len(base_times), V04_MAX_AUDIO_SLOTS)

        ar_model: V07SlotARModel = self.model  # type: ignore[assignment]
        max_a = min(ar_model.max_slots, V04_MAX_AUDIO_SLOTS)

        slot_mel = np.zeros((max_a, mel.shape[0]), dtype=np.float32)
        slot_onset = np.zeros(max_a, dtype=np.float32)
        beat_idx = np.zeros(max_a, dtype=np.float32)
        audio_mask = np.zeros(max_a, dtype=np.float32)

        padded_times = [to_padded(t, offset_sec) for t in base_times[:n_slots]]
        for si, pt in enumerate(padded_times):
            sm, so = sample_at_time(mel, mel_times, oenv, oenv_times, pt)
            slot_mel[si] = sm
            slot_onset[si] = so
            beat_idx[si] = si / max(n_slots, 1)
            audio_mask[si] = 1.0

        diff = float(run_kw.get("difficulty", self._difficulty))
        diff_t = torch.full((1,), diff, dtype=torch.float32, device=self.device)

        labels = ar_model.generate(
            slot_mel=torch.from_numpy(slot_mel).unsqueeze(0).to(self.device),
            slot_onset=torch.from_numpy(slot_onset).unsqueeze(0).to(self.device),
            slot_beat_idx=torch.from_numpy(beat_idx).unsqueeze(0).to(self.device),
            audio_mask=torch.from_numpy(audio_mask).unsqueeze(0).to(self.device),
            difficulty=diff_t,
            max_steps=n_slots,
        )
        v01 = labels[0].cpu().numpy()
        note_idx = V01_TO_FULL[v01]

        stage = V01_STAGE
        slots: list[GridSlot] = []
        for i in range(n_slots):
            slots.append(
                GridSlot(
                    chart_time=base_times[i],
                    padded_time=padded_times[i],
                    note_idx=int(note_idx[i]),
                    gogo=0,
                    scroll_bucket=3,
                )
            )

        return InferenceResult(
            offset_sec=offset_sec,
            bpm=bpm,
            segments=segments,
            beat_backend=beat_backend,
            stage_slots={stage: slots},
            duration_chart_sec=duration_chart,
        )
