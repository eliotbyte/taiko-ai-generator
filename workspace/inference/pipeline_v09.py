"""v0.9 event AR inference: GAP/DON/KA decode onto the Normal grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from train.constants import V01_STAGE, V04_MAX_AUDIO_SLOTS
from train.grid import GridSlot, synth_chart_beats, to_padded
from train.v01_labels import V01_TO_FULL
from train.v09_model import V09EventModel
from train.v09_tokens import event_tokens_to_labels

from .pipeline import ChartInference, InferenceResult


class V09EventChartInference(ChartInference):
    """Full-song event decode → Normal GridSlots."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(self.model, V09EventModel):
            raise TypeError("V09EventChartInference requires V09EventModel")

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path,
        *,
        device: str = "auto",
    ) -> "V09EventChartInference":
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = V09EventModel(
            d_model=int(ckpt.get("d_model", 256)),
            n_heads=int(ckpt.get("n_heads", 4)),
            n_layers=int(ckpt.get("n_layers", 4)),
            max_slots=int(ckpt.get("max_slots", V04_MAX_AUDIO_SLOTS)),
            max_seq=int(ckpt.get("max_seq", 1024)),
        )
        model.load_state_dict(ckpt["model"], strict=False)
        model.to(torch.device(device))
        model.eval()
        return cls(None, model=model, device=device)

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        device: str = "auto",
    ) -> "V09EventChartInference":
        return cls(None, model=model, device=device)

    def _infer_stages(self) -> tuple[str, ...]:
        return (V01_STAGE,)

    def run(self, audio_path: Path, **run_kw) -> InferenceResult:
        from chart_parser import bpm_timeline_from_file
        from preprocess.beat_this_feats import estimate_bpm_from_beats
        from preprocess.offset_predict import predict_offset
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
            bpm = (
                float(segments[0].bpm)
                if segments
                else estimate_bpm_from_beats(beats_padded)
            )

        mel, mel_times, oenv, oenv_times = compute_mel_and_onset(y, sr)
        base_times = synth_chart_beats(segments, duration_chart)
        n_slots = min(len(base_times), V04_MAX_AUDIO_SLOTS)

        ar_model: V09EventModel = self.model  # type: ignore[assignment]
        max_a = min(ar_model.max_slots, V04_MAX_AUDIO_SLOTS)

        slot_mel = np.zeros((max_a, mel.shape[0]), dtype=np.float32)
        slot_onset = np.zeros(max_a, dtype=np.float32)
        slot_bpm = np.zeros(max_a, dtype=np.float32)
        audio_mask = np.zeros(max_a, dtype=np.float32)

        padded_times = [to_padded(t, offset_sec) for t in base_times[:n_slots]]
        times_arr = np.asarray(base_times[:n_slots], dtype=np.float32)
        if n_slots == 1:
            dt = np.array([0.125], dtype=np.float32)
        else:
            dt = np.diff(times_arr, append=times_arr[-1] + (times_arr[-1] - times_arr[-2]))
        bpm_feat = np.clip(60.0 / (np.maximum(dt, 0.01) * 4.0) / 300.0, 0.1, 1.0)

        for si, pt in enumerate(padded_times):
            sm, so = sample_at_time(mel, mel_times, oenv, oenv_times, pt)
            slot_mel[si] = sm
            slot_onset[si] = so
            slot_bpm[si] = float(bpm_feat[si])
            audio_mask[si] = 1.0

        tokens = ar_model.generate(
            slot_mel=torch.from_numpy(slot_mel).unsqueeze(0).to(self.device),
            slot_onset=torch.from_numpy(slot_onset).unsqueeze(0).to(self.device),
            slot_bpm=torch.from_numpy(slot_bpm).unsqueeze(0).to(self.device),
            audio_mask=torch.from_numpy(audio_mask).unsqueeze(0).to(self.device),
            max_steps=int(run_kw.get("max_steps", ar_model.max_seq)),
            type_temperature=float(run_kw.get("type_temperature", 0.85)),
            max_same_hit_run=int(run_kw.get("max_same_hit_run", 2)),
            seed=run_kw.get("seed"),
        )[0].detach().cpu().numpy()
        v01 = event_tokens_to_labels(tokens, n_slots)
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
