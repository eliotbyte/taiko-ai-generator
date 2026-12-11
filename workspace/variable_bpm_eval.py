#!/usr/bin/env python3
"""
Evaluate beat/BPM detection on variable-BPM songs (#BPMCHANGE).

Compares multiple beat backends against ground truth from chart notation.

Backends:
  - librosa  (beat_track + rhythm.tempo)
  - aubio    (tempo onset detector; works on Windows)
  - madmom   (RNNBeatProcessor + DBN; optional, often Linux-only)

  - beat_this (ISMIR 2024 transformer; pip install beat-this)

Usage:
  python workspace/variable_bpm_eval.py --backends librosa,aubio --limit 20
  python workspace/variable_bpm_eval.py --backends beat_this --sample 50 --merge
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import librosa
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "workspace") not in sys.path:
    sys.path.insert(0, str(_ROOT / "workspace"))

from chart_parser import BpmSegment, bpm_timeline_from_file  # noqa: E402

UNIFIED = _ROOT / "workspace" / "data" / "unified.jsonl"
AUDIO_ANALYSIS = _ROOT / "reports" / "audio_analysis_data.json"
OUT_JSON = _ROOT / "reports" / "variable_bpm_eval_data.json"
OUT_MD = _ROOT / "reports" / "variable_bpm_eval.md"

TARGET_SR = 22050
BEATS_PER_CHUNK = 8
BEAT_MATCH_TOL_SEC = 0.05
MIN_CHUNK_SEC = 1.0
AUBIO_HOP = 512
AUBIO_WIN = 1024

# Lazy optional backends
_aubio = None
_madmom_proc = None
_beat_this = None


def _get_aubio():
    global _aubio
    if _aubio is None:
        import aubio

        _aubio = aubio
    return _aubio


def _rel_path(rel: str) -> Path:
    return Path(rel.replace("\\", "/"))


def _get_madmom_proc():
    global _madmom_proc
    if _madmom_proc is None:
        import collections
        import collections.abc

        if not hasattr(collections, "MutableSequence"):
            collections.MutableSequence = collections.abc.MutableSequence

        # madmom 0.16.1 uses removed numpy aliases
        if not hasattr(np, "float"):
            np.float = float  # type: ignore[attr-defined]
        if not hasattr(np, "int"):
            np.int = int  # type: ignore[attr-defined]

        from madmom.features.beats import DBNBeatTrackingProcessor, RNNBeatProcessor

        act = RNNBeatProcessor()
        _madmom_proc = (act, DBNBeatTrackingProcessor(fps=100))
    return _madmom_proc


@dataclass
class BackendMetrics:
    segment_bpm_mae: float | None = None
    chunk_bpm_mae: float | None = None
    chunk_ioi_bpm_mae: float | None = None
    beat_precision: float | None = None
    beat_recall: float | None = None
    beat_f1: float | None = None
    error: str | None = None


@dataclass
class SongMetrics:
    id: str
    n_bpm_segments: int
    backends: dict[str, BackendMetrics] = field(default_factory=dict)
    error: str | None = None


def load_unified(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_excluded_ids() -> set[str]:
    if not AUDIO_ANALYSIS.is_file():
        return set()
    data = json.loads(AUDIO_ANALYSIS.read_text(encoding="utf-8"))
    return {s["id"] for s in data.get("chart_over_audio_samples", [])}


def offset_pad(offset_sec: float) -> float:
    return max(0.0, -offset_sec)


def to_padded(t_sec: float, offset_sec: float) -> float:
    return t_sec + offset_pad(offset_sec)


def load_audio_mono(path: Path, offset_sec: float) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    pad = offset_pad(offset_sec)
    if pad > 0:
        y = np.concatenate([np.zeros(int(pad * sr), dtype=y.dtype), y])
    return y, sr


def segment_end(segments: list[BpmSegment], idx: int, song_end_sec: float) -> float:
    if idx + 1 < len(segments):
        return segments[idx + 1].start_sec
    return song_end_sec


def synth_quarter_beats(
    segments: list[BpmSegment], end_sec: float, offset_sec: float
) -> list[float]:
    beats: list[float] = []
    for i, seg in enumerate(segments):
        t_end = segment_end(segments, i, end_sec)
        period = 60.0 / seg.bpm
        t = seg.start_sec
        while t < t_end - 1e-9:
            beats.append(to_padded(t, offset_sec))
            t += period
    return beats


def gt_beat_chunks(
    segments: list[BpmSegment],
    end_sec: float,
    offset_sec: float,
    beats_per_chunk: int = BEATS_PER_CHUNK,
) -> list[dict]:
    chunks: list[dict] = []
    for i, seg in enumerate(segments):
        t_end = segment_end(segments, i, end_sec)
        period = 60.0 / seg.bpm
        t = seg.start_sec
        span = beats_per_chunk * period
        while t + span <= t_end + 1e-9:
            p0 = to_padded(t, offset_sec)
            p1 = to_padded(t + span, offset_sec)
            if p1 - p0 >= MIN_CHUNK_SEC:
                chunks.append(
                    {
                        "start_padded": p0,
                        "end_padded": p1,
                        "gt_bpm": seg.bpm,
                    }
                )
            t += span
    return chunks


def fold_tempo_octave(est: float, ref: float) -> float:
    if est <= 0 or ref <= 0:
        return est
    while est < ref * 0.75:
        est *= 2.0
    while est > ref * 1.5:
        est /= 2.0
    return est


def tempo_from_ioi(beats: np.ndarray, t0: float, t1: float, ref_bpm: float | None) -> float | None:
    """Local BPM from median inter-beat interval in [t0, t1]."""
    if len(beats) < 2:
        return None
    mask = (beats >= t0) & (beats <= t1)
    local = beats[mask]
    if len(local) < 2:
        return None
    ioi = np.diff(local)
    ioi = ioi[(ioi > 0.15) & (ioi < 2.0)]
    if len(ioi) == 0:
        return None
    bpm = 60.0 / float(np.median(ioi))
    if ref_bpm is not None:
        bpm = fold_tempo_octave(bpm, ref_bpm)
    return bpm


def librosa_estimate_tempo(y: np.ndarray, sr: int, ref_bpm: float | None) -> float | None:
    if len(y) < sr:
        return None
    try:
        tempo = librosa.feature.rhythm.tempo(y=y, sr=sr, aggregate=None)
        if tempo is None or len(tempo) == 0:
            return None
        val = float(np.median(tempo))
        if ref_bpm is not None:
            val = fold_tempo_octave(val, ref_bpm)
        return val
    except Exception:
        return None


def librosa_detect_beats(y: np.ndarray, sr: int) -> np.ndarray:
    _, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    return librosa.frames_to_time(beat_frames, sr=sr)


def aubio_detect_beats(y: np.ndarray, sr: int) -> np.ndarray:
    aubio = _get_aubio()
    hop = AUBIO_HOP
    tempo = aubio.tempo("default", AUBIO_WIN, hop, sr)
    beats: list[float] = []
    n_frames = int(np.ceil(len(y) / hop))
    for i in range(n_frames):
        start = i * hop
        chunk = y[start : start + hop]
        if len(chunk) < hop:
            chunk = np.pad(chunk, (0, hop - len(chunk)))
        if tempo(chunk.astype(np.float32))[0]:
            beats.append(float(tempo.get_last_s()))
    return np.array(beats, dtype=np.float64)


def aubio_estimate_tempo(y: np.ndarray, sr: int, ref_bpm: float | None) -> float | None:
    aubio = _get_aubio()
    hop = AUBIO_HOP
    tempo_obj = aubio.tempo("default", AUBIO_WIN, hop, sr)
    n_frames = max(1, len(y) // hop)
    for i in range(n_frames):
        start = i * hop
        chunk = y[start : start + hop]
        if len(chunk) < hop:
            chunk = np.pad(chunk, (0, hop - len(chunk)))
        tempo_obj(chunk.astype(np.float32))
    bpm = float(tempo_obj.get_bpm())
    if bpm <= 0:
        return None
    if ref_bpm is not None:
        bpm = fold_tempo_octave(bpm, ref_bpm)
    return bpm


def _get_beat_this():
    global _beat_this
    if _beat_this is None:
        import torch
        from beat_this.inference import Audio2Beats

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Beat This! (device={device})...", flush=True)
        _beat_this = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)
    return _beat_this


def beat_this_detect_beats(y: np.ndarray, sr: int) -> np.ndarray:
    _, beats = _get_beat_this()(y.astype(np.float32), sr)
    return np.asarray(beats, dtype=np.float64)


def beat_this_estimate_tempo(y: np.ndarray, sr: int, ref_bpm: float | None) -> float | None:
    return tempo_from_ioi(beat_this_detect_beats(y, sr), 0.0, len(y) / sr, ref_bpm)


def madmom_detect_beats(y: np.ndarray, sr: int) -> np.ndarray:
    act, tracker = _get_madmom_proc()
    # madmom expects native file sr; resample to 44100 for model
    if sr != 44100:
        y44 = librosa.resample(y, orig_sr=sr, target_sr=44100)
        fps = 100
        # RNNBeatProcessor works on audio path or signal at 44100/22050
        activation = act(y44, sample_rate=44100)
        beats = tracker(activation)
        # scale times back if needed - madmom returns seconds at 44100 processing
        return np.asarray(beats, dtype=np.float64)
    activation = act(y, sample_rate=sr)
    return np.asarray(tracker(activation), dtype=np.float64)


def madmom_estimate_tempo(y: np.ndarray, sr: int, ref_bpm: float | None) -> float | None:
    beats = madmom_detect_beats(y, sr)
    if len(beats) < 2:
        return None
    ioi = np.diff(beats)
    ioi = ioi[(ioi > 0.15) & (ioi < 2.0)]
    if len(ioi) == 0:
        return None
    bpm = 60.0 / float(np.median(ioi))
    if ref_bpm is not None:
        bpm = fold_tempo_octave(bpm, ref_bpm)
    return bpm


@dataclass(frozen=True)
class BeatBackend:
    name: str
    detect_beats: Callable[[np.ndarray, int], np.ndarray]
    estimate_tempo: Callable[[np.ndarray, int, float | None], float | None]


BACKENDS: dict[str, BeatBackend] = {
    "librosa": BeatBackend("librosa", librosa_detect_beats, librosa_estimate_tempo),
    "aubio": BeatBackend("aubio", aubio_detect_beats, aubio_estimate_tempo),
    "madmom": BeatBackend("madmom", madmom_detect_beats, madmom_estimate_tempo),
    "beat_this": BeatBackend("beat_this", beat_this_detect_beats, beat_this_estimate_tempo),
}


def beat_prf(
    detected: np.ndarray, ground_truth: list[float], tol: float = BEAT_MATCH_TOL_SEC
) -> tuple[float, float, float]:
    if len(detected) == 0 or len(ground_truth) == 0:
        return 0.0, 0.0, 0.0

    gt = sorted(ground_truth)
    used_gt: set[int] = set()
    hits = 0
    for d in detected:
        best_i = None
        best_dist = tol + 1.0
        for i, g in enumerate(gt):
            if i in used_gt:
                continue
            dist = abs(d - g)
            if dist <= tol and dist < best_dist:
                best_dist = dist
                best_i = i
        if best_i is not None:
            used_gt.add(best_i)
            hits += 1

    precision = hits / len(detected)
    recall = hits / len(gt)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def mae_abs(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.mean(abs(v) for v in values))


def evaluate_backend(
    backend: BeatBackend,
    y: np.ndarray,
    sr: int,
    segments: list[BpmSegment],
    song_end: float,
    offset: float,
) -> BackendMetrics:
    try:
        det_beats = backend.detect_beats(y, sr)

        seg_errors: list[float] = []
        for i, seg in enumerate(segments):
            t0 = to_padded(seg.start_sec, offset)
            t1 = to_padded(segment_end(segments, i, song_end), offset)
            i0 = max(0, int(t0 * sr))
            i1 = min(len(y), int(t1 * sr))
            if i1 - i0 < int(MIN_CHUNK_SEC * sr):
                continue
            est = backend.estimate_tempo(y[i0:i1], sr, ref_bpm=seg.bpm)
            if est is not None:
                seg_errors.append(est - seg.bpm)

        chunks = gt_beat_chunks(segments, song_end, offset)
        chunk_errors: list[float] = []
        chunk_ioi_errors: list[float] = []
        for ch in chunks:
            p0, p1 = ch["start_padded"], ch["end_padded"]
            i0, i1 = int(p0 * sr), int(p1 * sr)
            if i1 <= i0:
                continue
            est = backend.estimate_tempo(y[i0:i1], sr, ref_bpm=ch["gt_bpm"])
            if est is not None:
                chunk_errors.append(est - ch["gt_bpm"])
            ioi_est = tempo_from_ioi(det_beats, p0, p1, ch["gt_bpm"])
            if ioi_est is not None:
                chunk_ioi_errors.append(ioi_est - ch["gt_bpm"])

        gt_beats = synth_quarter_beats(segments, song_end, offset)
        prec, rec_, f1 = beat_prf(det_beats, gt_beats)

        return BackendMetrics(
            segment_bpm_mae=mae_abs(seg_errors),
            chunk_bpm_mae=mae_abs(chunk_errors),
            chunk_ioi_bpm_mae=mae_abs(chunk_ioi_errors),
            beat_precision=round(prec, 4),
            beat_recall=round(rec_, 4),
            beat_f1=round(f1, 4),
        )
    except Exception as e:
        return BackendMetrics(error=str(e))


def evaluate_song(rec: dict, backend_names: list[str]) -> SongMetrics:
    sid = rec["id"]
    try:
        tja_path = _ROOT / _rel_path(rec["tja_path"])
        audio_path = _ROOT / _rel_path(rec["audio_path"])
        offset = float(rec["offset"])
        duration = float(rec["duration_sec"])

        segments = bpm_timeline_from_file(tja_path)
        if len(segments) < 2:
            return SongMetrics(
                id=sid,
                n_bpm_segments=len(segments),
                error="no BPM changes in timeline",
            )

        y, sr = load_audio_mono(audio_path, offset)
        song_end = max(duration, segments[-1].start_sec + 1.0)

        metrics: dict[str, BackendMetrics] = {}
        for name in backend_names:
            metrics[name] = evaluate_backend(BACKENDS[name], y, sr, segments, song_end, offset)

        return SongMetrics(id=sid, n_bpm_segments=len(segments), backends=metrics)
    except Exception as e:
        return SongMetrics(id=sid, n_bpm_segments=0, error=str(e))


def summarize_metric(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    s = sorted(values)
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "p10": round(s[int(0.1 * (len(s) - 1))], 3),
        "p90": round(s[int(0.9 * (len(s) - 1))], 3),
    }


def sample_songs(records: list[dict], n: int, seed: int) -> list[dict]:
    if n <= 0 or n >= len(records):
        return records
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(records)), n))
    return [records[i] for i in idx]


def _worker_task(payload: tuple[dict, list[str]]) -> SongMetrics:
    rec, backend_names = payload
    return evaluate_song(rec, backend_names)


def merge_song_results(existing: list[dict], new_results: list[SongMetrics]) -> list[dict]:
    by_id = {s["id"]: s for s in existing}
    for m in new_results:
        row = {
            "id": m.id,
            "n_bpm_segments": m.n_bpm_segments,
            "error": m.error,
            "backends": {k: asdict(v) for k, v in m.backends.items()},
        }
        if m.id in by_id:
            by_id[m.id].setdefault("backends", {}).update(row["backends"])
            if m.error is None:
                by_id[m.id]["n_bpm_segments"] = row["n_bpm_segments"]
                by_id[m.id]["error"] = None
        else:
            by_id[m.id] = row
    return list(by_id.values())


def song_dicts_to_metrics(rows: list[dict]) -> list[SongMetrics]:
    out: list[SongMetrics] = []
    for row in rows:
        backends = {
            k: BackendMetrics(**v) for k, v in row.get("backends", {}).items()
        }
        out.append(
            SongMetrics(
                id=row["id"],
                n_bpm_segments=row.get("n_bpm_segments", 0),
                backends=backends,
                error=row.get("error"),
            )
        )
    return out


def run_eval_parallel(
    variable: list[dict],
    backend_names: list[str],
    workers: int,
    verbose: bool,
) -> list[SongMetrics]:
    if workers <= 1:
        results: list[SongMetrics] = []
        for i, rec in enumerate(variable):
            m = evaluate_song(rec, backend_names)
            results.append(m)
            if verbose or (i + 1) % 25 == 0:
                _print_progress(i + 1, len(variable), rec["id"], m, backend_names)
        return results

    results: list[SongMetrics] = []
    tasks = [(rec, backend_names) for rec in variable]
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker_task, t): t[0]["id"] for t in tasks}
        for fut in as_completed(futures):
            done += 1
            m = fut.result()
            results.append(m)
            if verbose or done % 25 == 0:
                _print_progress(done, len(variable), m.id, m, backend_names)
    results.sort(key=lambda r: r.id)
    return results


def _print_progress(
    i: int, total: int, sid: str, m: SongMetrics, backend_names: list[str]
) -> None:
    parts = []
    if m.error:
        parts.append(f"ERR={m.error}")
    else:
        for bn in backend_names:
            bm = m.backends.get(bn)
            if bm and not bm.error:
                parts.append(f"{bn}:ioi={bm.chunk_ioi_bpm_mae} f1={bm.beat_f1}")
    print(f"  [{i}/{total}] {sid}: {' '.join(parts)}")


def collect_backend_summary(results: list[SongMetrics], backend: str) -> dict:
    ok = [r for r in results if r.error is None and backend in r.backends]
    bm = [r.backends[backend] for r in ok if r.backends[backend].error is None]
    return {
        "ok": len(bm),
        "segment_bpm_mae": summarize_metric(
            [m.segment_bpm_mae for m in bm if m.segment_bpm_mae is not None]
        ),
        "chunk_bpm_mae": summarize_metric(
            [m.chunk_bpm_mae for m in bm if m.chunk_bpm_mae is not None]
        ),
        "chunk_ioi_bpm_mae": summarize_metric(
            [m.chunk_ioi_bpm_mae for m in bm if m.chunk_ioi_bpm_mae is not None]
        ),
        "beat_f1": summarize_metric([m.beat_f1 for m in bm if m.beat_f1 is not None]),
        "beat_recall": summarize_metric(
            [m.beat_recall for m in bm if m.beat_recall is not None]
        ),
    }


def write_report(summary: dict) -> None:
    backends = summary["backends"]
    sample_note = ""
    if summary.get("sample_size") and summary["sample_size"] < summary.get("evaluated_pool", 0):
        sample_note = (
            f"\n**Note:** metrics computed on **{summary['sample_size']}**-song sample "
            f"(seed={summary.get('sample_seed', '?')}) from {summary['evaluated_pool']} variable-BPM songs.\n"
        )
    lines = [
        "# Variable BPM Evaluation",
        "",
        "**Script:** `workspace/variable_bpm_eval.py`",
        "**Data:** `reports/variable_bpm_eval_data.json`",
        "",
        "## Method",
        "",
        "- **Ground truth:** `#BPMCHANGE` timeline from `.tja`.",
        "- **Audio:** mono 22050 Hz, front-padded for negative `OFFSET`.",
        "- **Chunk BPM:** `rhythm.tempo` / aubio tempo on 8-beat GT windows.",
        "- **Chunk IOI BPM:** `60 / median(IOI)` from detected beats in chunk (inference-style).",
        "- **beat_this:** [Beat This!](https://arxiv.org/abs/2407.21658) transformer (`dbn=False`).",
        f"- **Beat match tolerance:** ±{int(BEAT_MATCH_TOL_SEC * 1000)} ms vs quarter-note GT grid.",
        "",
        f"**Backends:** {', '.join(backends.keys())}",
        sample_note,
        "## Backend comparison",
        "",
        "| Backend | Segment BPM MAE | Chunk BPM MAE | Chunk IOI BPM MAE | Beat F1 | Beat recall |",
        "|---------|----------------:|--------------:|------------------:|--------:|------------:|",
    ]
    for name, stats in backends.items():
        seg = stats["segment_bpm_mae"]
        ch = stats["chunk_bpm_mae"]
        ioi = stats["chunk_ioi_bpm_mae"]
        f1 = stats["beat_f1"]
        rec = stats["beat_recall"]
        lines.append(
            f"| {name} "
            f"| {seg['median'] if seg['count'] else '—'} "
            f"| {ch['median'] if ch['count'] else '—'} "
            f"| {ioi['median'] if ioi['count'] else '—'} "
            f"| {f1['median'] if f1['count'] else '—'} "
            f"| {rec['median'] if rec['count'] else '—'} |"
        )

    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"| | Value |",
            f"|--|------:|",
        f"| Songs with `#BPMCHANGE` | {summary['total_variable_bpm']} |",
        f"| Evaluated (this run) | {summary['sample_size']} |",
        f"| Pool size | {summary.get('evaluated_pool', summary['sample_size'])} |",
            f"| Song-level errors | {summary['errors']} |",
            "",
            "## Notes",
            "",
            "- **madmom** requires separate install (often fails on Windows/Python 3.12).",
            "- **Chunk IOI BPM** = what you'd use at inference: beats → local tempo, no spectral tempo.",
            "- Beat F1 vs synthetic quarter grid; low on dense/medley charts is expected.",
            "",
        ]
    )

    # Per-backend best/worst by chunk_ioi_bpm_mae
    for bname in backends:
        ranked = sorted(
            [
                r
                for r in summary["songs"]
                if r.get("backends", {}).get(bname, {}).get("chunk_ioi_bpm_mae") is not None
            ],
            key=lambda r: r["backends"][bname]["chunk_ioi_bpm_mae"],
            reverse=True,
        )
        lines.append(f"### Worst 5 — {bname} (chunk IOI BPM MAE)")
        lines.append("")
        lines.append("| Song | IOI MAE | Beat F1 |")
        lines.append("|------|--------:|--------:|")
        for row in ranked[:5]:
            m = row["backends"][bname]
            lines.append(f"| {row['id']} | {m['chunk_ioi_bpm_mae']} | {m['beat_f1']} |")
        lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def resolve_backends(requested: list[str]) -> list[str]:
    available = []
    for name in requested:
        if name not in BACKENDS:
            print(f"Unknown backend: {name}", file=sys.stderr)
            continue
        if name == "madmom":
            try:
                _get_madmom_proc()
            except Exception as e:
                print(f"Skipping madmom (not installed): {e}", file=sys.stderr)
                continue
        if name == "aubio":
            try:
                _get_aubio()
            except Exception as e:
                print(f"Skipping aubio: {e}", file=sys.stderr)
                continue
        if name == "beat_this":
            try:
                _get_beat_this()
            except Exception as e:
                print(f"Skipping beat_this: {e}", file=sys.stderr)
                continue
        available.append(name)
    return available


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate BPM detection vs chart labels")
    parser.add_argument("--limit", type=int, default=0, help="Max songs (0 = all)")
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Random sample size (0 = all). ~100 enough for backend comparison.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for --sample")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel workers (beat_this/madmom: use 1; librosa/aubio: 4–8)",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge new backend results into existing OUT_JSON (by song id)",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--backends",
        default="librosa,aubio,madmom",
        help="Comma-separated backends (default: librosa,aubio,madmom)",
    )
    args = parser.parse_args()

    backend_names = resolve_backends([b.strip() for b in args.backends.split(",") if b.strip()])
    if not backend_names:
        print("No backends available", file=sys.stderr)
        return 1

    if not UNIFIED.is_file():
        print(f"Missing {UNIFIED}", file=sys.stderr)
        return 1

    excluded = load_excluded_ids()
    all_recs = load_unified(UNIFIED)
    pool = [r for r in all_recs if r.get("has_bpmchange") and r["id"] not in excluded]
    if args.limit > 0:
        pool = pool[: args.limit]
    variable = sample_songs(pool, args.sample, args.seed) if args.sample > 0 else pool

    print(
        f"Evaluating {len(variable)}/{len(pool)} songs | backends: {', '.join(backend_names)} "
        f"| workers={args.workers} (excluded {len(excluded)} overruns)"
    )

    results = run_eval_parallel(variable, backend_names, args.workers, args.verbose)
    ok = [r for r in results if r.error is None]

    if args.merge and OUT_JSON.is_file():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        merged_rows = merge_song_results(prev.get("songs", []), results)
        all_metrics = song_dicts_to_metrics(merged_rows)
        all_backend_names = sorted(
            {b for s in merged_rows for b in s.get("backends", {}).keys()}
        )
        backend_summaries = {b: collect_backend_summary(all_metrics, b) for b in all_backend_names}
        song_rows = merged_rows
        eval_count = len(variable)
    else:
        backend_summaries = {b: collect_backend_summary(results, b) for b in backend_names}
        song_rows = [
            {
                "id": r.id,
                "n_bpm_segments": r.n_bpm_segments,
                "error": r.error,
                "backends": {k: asdict(v) for k, v in r.backends.items()},
            }
            for r in results
        ]
        eval_count = len(variable)

    summary = {
        "total_variable_bpm": sum(1 for r in all_recs if r.get("has_bpmchange")),
        "evaluated_pool": len(pool),
        "sample_size": eval_count,
        "sample_seed": args.seed if args.sample > 0 else None,
        "ok": len(ok),
        "errors": len(results) - len(ok),
        "workers": args.workers,
        "backends": backend_summaries,
        "songs": song_rows,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(summary)

    print(f"\nDone. {len(ok)}/{len(variable)} ok.")
    for bname, stats in backend_summaries.items():
        ch = stats["chunk_ioi_bpm_mae"]
        f1 = stats["beat_f1"]
        n = ch.get("count", 0)
        if n:
            print(f"  {bname} (n={n}): chunk IOI MAE median={ch['median']}, beat F1 median={f1.get('median', '—')}")
    print(f"Report: {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
