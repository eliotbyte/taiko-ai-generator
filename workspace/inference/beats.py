"""Beat This! beats → BPM timeline for inference grid."""

from __future__ import annotations

import numpy as np

from chart_parser import BpmSegment

from train.grid import offset_pad


def padded_to_chart_time(padded_sec: float, offset_sec: float) -> float:
    return padded_sec - offset_pad(offset_sec)


def chart_to_padded_time(chart_sec: float, offset_sec: float) -> float:
    return chart_sec + offset_pad(offset_sec)


def _fold_bpm(bpm: float) -> float:
    while bpm < 60:
        bpm *= 2
    while bpm > 220:
        bpm /= 2
    return bpm


def beats_to_bpm_segments(
    beats_padded: np.ndarray,
    offset_sec: float,
    duration_chart_sec: float,
    *,
    rel_tol: float = 0.04,
) -> list[BpmSegment]:
    """Merge Beat This! quarter-beat times into `#BPMCHANGE` segments (chart time)."""
    if len(beats_padded) < 2:
        bpm = 120.0
        return [BpmSegment(start_sec=0.0, bpm=bpm)]

    chart_beats = np.array(
        [padded_to_chart_time(float(t), offset_sec) for t in beats_padded],
        dtype=np.float64,
    )
    chart_beats = chart_beats[chart_beats < duration_chart_sec + 1.0]
    if len(chart_beats) < 2:
        return [BpmSegment(start_sec=0.0, bpm=120.0)]

    ioi = np.diff(chart_beats)
    ok = (ioi > 0.15) & (ioi < 2.0)
    if not np.any(ok):
        bpm = _fold_bpm(60.0 / float(np.median(ioi)))
        return [BpmSegment(start_sec=max(0.0, float(chart_beats[0])), bpm=bpm)]

    bpms = 60.0 / ioi
    segments: list[BpmSegment] = []
    seg_start = float(chart_beats[0])
    seg_bpms = [float(_fold_bpm(bpms[0]))]

    for i in range(1, len(bpms)):
        cur = float(_fold_bpm(bpms[i]))
        ref = float(np.median(seg_bpms))
        if ref > 0 and abs(cur - ref) / ref <= rel_tol:
            seg_bpms.append(cur)
            continue
        segments.append(BpmSegment(start_sec=seg_start, bpm=float(np.median(seg_bpms))))
        seg_start = float(chart_beats[i])
        seg_bpms = [cur]

    segments.append(BpmSegment(start_sec=seg_start, bpm=float(np.median(seg_bpms))))

    if segments[0].start_sec > 0.05:
        segments.insert(0, BpmSegment(start_sec=0.0, bpm=segments[0].bpm))
    else:
        segments[0] = BpmSegment(start_sec=0.0, bpm=segments[0].bpm)

    if len(segments) > 32:
        ioi_all = np.diff(chart_beats)
        ioi_all = ioi_all[(ioi_all > 0.15) & (ioi_all < 2.0)]
        bpm = _fold_bpm(60.0 / float(np.median(ioi_all))) if len(ioi_all) else 120.0
        segments = [BpmSegment(start_sec=0.0, bpm=bpm)]

    return segments


def estimate_duration_chart(len_padded_sec: float, offset_sec: float) -> float:
    return max(0.0, len_padded_sec - offset_pad(offset_sec))


def detect_beats(
    y: np.ndarray, sr: int, *, device: str | None = None
) -> tuple[np.ndarray, str]:
    """Beat track for inference; Beat This! with librosa fallback."""
    try:
        from preprocess.beat_this_feats import detect_beats_beat_this

        beats, _ = detect_beats_beat_this(y, sr, device=device)
        if len(beats) >= 2:
            return np.asarray(beats, dtype=np.float64), "beat_this"
    except Exception:
        pass

    from preprocess.audio_feats import detect_beats_librosa

    beats = detect_beats_librosa(y, sr)
    return np.asarray(beats, dtype=np.float64), "librosa"
