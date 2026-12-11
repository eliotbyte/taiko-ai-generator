#!/usr/bin/env python3
"""
Analyze audio paired with unified dataset (STEP_07).

Reads workspace/data/unified.jsonl, probes each audio_path.
Writes reports/audio_analysis_data.json
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from mutagen.oggvorbis import OggVorbis

_ROOT = Path(__file__).resolve().parents[1]
UNIFIED = _ROOT / "workspace" / "data" / "unified.jsonl"
OUT = _ROOT / "reports" / "audio_analysis_data.json"

SILENCE_AMP = 0.01  # max abs amplitude threshold
CHART_OVERRUN_TOL = 2.0  # seconds chart may exceed audio
LONG_TAIL_SEC = 20.0  # trailing audio after last note


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p / 100
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return round(s[f], 4)
    return round(s[f] + (s[c] - s[f]) * (k - f), 4)


def summarize(vals: list[float]) -> dict:
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "mean": round(statistics.mean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "p10": percentile(vals, 10),
        "p90": percentile(vals, 90),
    }


def chart_end_sec(record: dict) -> float:
    end = 0.0
    for diff in record.get("difficulties", {}).values():
        for ev in diff.get("events", []):
            end = max(end, float(ev["time"]))
    return end


def chart_start_sec(record: dict) -> float:
    start = float("inf")
    for diff in record.get("difficulties", {}).values():
        for ev in diff.get("events", []):
            start = min(start, float(ev["time"]))
    if start == float("inf"):
        return 0.0
    return start


def probe_mutagen(audio_path: Path) -> dict | None:
    try:
        info = OggVorbis(audio_path).info
        return {
            "duration_sec": float(info.length),
            "bitrate": int(info.bitrate),
            "sample_rate": int(getattr(info, "sample_rate", 0) or 0),
            "channels": int(getattr(info, "channels", 0) or 0),
        }
    except Exception as e:
        return {"error": str(e)}


def probe_amplitude(audio_path: Path) -> dict:
    """Read first/last 5s only for peak/RMS (fast)."""
    try:
        with sf.SoundFile(audio_path) as f:
            sr = f.samplerate
            n = len(f)
            window = int(sr * 5)
            parts = []
            f.seek(0)
            parts.append(f.read(min(window, n), always_2d=True))
            if n > window:
                f.seek(max(0, n - window))
                parts.append(f.read(min(window, n), always_2d=True))
        mono = np.concatenate(parts, axis=0).mean(axis=1)
        peak = float(np.max(np.abs(mono)))
        rms = float(np.sqrt(np.mean(mono**2)))
        w = min(len(mono), int(sr * 2))
        lead_peak = float(np.max(np.abs(mono[:w]))) if w else 0.0
        tail_peak = float(np.max(np.abs(mono[-w:]))) if w else 0.0
        return {
            "peak": round(peak, 5),
            "rms": round(rms, 5),
            "lead_2s_peak": round(lead_peak, 5),
            "tail_2s_peak": round(tail_peak, 5),
            "likely_silent": peak < SILENCE_AMP,
        }
    except Exception as e:
        return {"error": str(e)}


def load_unified(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> int:
    if not UNIFIED.is_file():
        print(f"Missing {UNIFIED} — run dataset_builder.py first", file=sys.stderr)
        return 1

    records = load_unified(UNIFIED)
    durations: list[float] = []
    bitrates: list[int] = []
    sample_rates: list[int] = []
    channels_list: list[int] = []
    chart_ends: list[float] = []
    chart_starts: list[float] = []
    tail_gaps: list[float] = []  # audio_duration - chart_end
    overruns: list[dict] = []
    missing_files: list[str] = []
    silent_files: list[str] = []
    bitrate_counter: Counter = Counter()
    sr_counter: Counter = Counter()
    ch_counter: Counter = Counter()
    amp_sample: list[dict] = []

    for i, rec in enumerate(records):
        audio_rel = rec["audio_path"]
        audio_path = _ROOT / audio_rel.replace("/", "\\") if "\\" not in audio_rel else _ROOT / audio_rel
        if not audio_path.is_file():
            # try forward slashes on Windows
            audio_path = _ROOT / audio_rel
        if not audio_path.is_file():
            missing_files.append(rec["id"])
            continue

        meta = probe_mutagen(audio_path)
        if meta is None or "error" in meta:
            missing_files.append(rec["id"])
            continue

        dur = meta["duration_sec"]
        durations.append(dur)
        bitrates.append(meta["bitrate"])
        sample_rates.append(meta["sample_rate"])
        channels_list.append(meta["channels"])
        bitrate_counter[meta["bitrate"]] += 1
        sr_counter[meta["sample_rate"]] += 1
        ch_counter[meta["channels"]] += 1

        c_end = chart_end_sec(rec)
        c_start = chart_start_sec(rec)
        chart_ends.append(c_end)
        chart_starts.append(c_start)
        tail = dur - c_end
        tail_gaps.append(tail)

        if c_end > dur + CHART_OVERRUN_TOL:
            overruns.append(
                {
                    "id": rec["id"],
                    "chart_end_sec": round(c_end, 2),
                    "audio_sec": round(dur, 2),
                    "overrun_sec": round(c_end - dur, 2),
                }
            )

        # amplitude on every 10th song + all suspicious
        if i % 10 == 0 or tail > LONG_TAIL_SEC or c_end > dur:
            amp = probe_amplitude(audio_path)
            amp["id"] = rec["id"]
            amp_sample.append(amp)
            if amp.get("likely_silent"):
                silent_files.append(rec["id"])

    # Compare stored duration_sec in unified vs fresh probe
    stored_drift: list[float] = []
    for rec in records[:500]:
        ap = _ROOT / rec["audio_path"]
        if not ap.is_file():
            continue
        m = probe_mutagen(ap)
        if m and "duration_sec" in m and rec.get("duration_sec"):
            stored_drift.append(abs(m["duration_sec"] - rec["duration_sec"]))

    report = {
        "unified_songs": len(records),
        "audio_found": len(durations),
        "audio_missing": len(missing_files),
        "format": {"extension": "ogg", "codec": "vorbis"},
        "duration_sec": summarize(durations),
        "bitrate_bps": summarize([float(b) for b in bitrates]),
        "bitrate_distribution": dict(bitrate_counter.most_common(10)),
        "sample_rate_hz": summarize([float(s) for s in sample_rates]),
        "sample_rate_distribution": dict(sr_counter.most_common()),
        "channels": summarize([float(c) for c in channels_list]),
        "channels_distribution": dict(ch_counter.most_common()),
        "chart_end_sec": summarize(chart_ends),
        "chart_start_sec": summarize(chart_starts),
        "tail_gap_sec": summarize(tail_gaps),
        "chart_over_audio_count": len(overruns),
        "chart_over_audio_samples": overruns[:20],
        "long_tail_count": sum(1 for g in tail_gaps if g > LONG_TAIL_SEC),
        "negative_start_count": sum(1 for s in chart_starts if s < -0.01),
        "stored_duration_drift_sample": summarize(stored_drift),
        "amplitude_sample_size": len(amp_sample),
        "likely_silent_count": len(silent_files),
        "likely_silent_ids": silent_files[:10],
        "missing_audio_ids": missing_files[:20],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"analyzed {report['audio_found']}/{report['unified_songs']} "
        f"sr={report['sample_rate_distribution']} "
        f"overruns={report['chart_over_audio_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
