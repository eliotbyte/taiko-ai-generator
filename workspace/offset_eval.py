#!/usr/bin/env python3
"""
Evaluate OFFSET estimators vs GT from unified.jsonl.

Heuristic methods only (CNN training abandoned — see reports/offset_eval.md).

Usage:
  python workspace/offset_eval.py
  python workspace/offset_eval.py --limit 50
  python workspace/offset_eval.py --no-beat-this   # skip slow Beat This! methods
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_WORKSPACE = _ROOT / "workspace"
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from preprocess.audio_feats import (  # noqa: E402
    load_mono,
    onset_envelope,
    rel_audio_path,
)
from preprocess.offset_baselines import (  # noqa: E402
    beat_this_downbeat_offset,
    beat_this_phase_search_offset,
    first_onset_baseline,
    heuristic_offset,
    median_baseline,
    phase_search_offset,
)

UNIFIED = _WORKSPACE / "data" / "unified.jsonl"
SPLIT = _WORKSPACE / "data" / "split.json"
AUDIO_ANALYSIS = _ROOT / "reports" / "audio_analysis_data.json"
OUT_JSON = _ROOT / "reports" / "offset_eval_data.json"
OUT_MD = _ROOT / "reports" / "offset_eval.md"


@dataclass
class Metrics:
    name: str
    mae: float
    median_ae: float
    p90_ae: float
    within_100ms: float
    within_250ms: float
    n: int


def load_excluded() -> set[str]:
    if not AUDIO_ANALYSIS.is_file():
        return set()
    data = json.loads(AUDIO_ANALYSIS.read_text(encoding="utf-8"))
    return {s["id"] for s in data.get("chart_over_audio_samples", [])}


def load_records() -> list[dict]:
    out = []
    with UNIFIED.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def summarize(name: str, errors: list[float]) -> Metrics:
    ae = [abs(e) for e in errors]
    s = sorted(ae)
    n = len(ae)
    return Metrics(
        name=name,
        mae=round(statistics.mean(ae), 4),
        median_ae=round(statistics.median(ae), 4),
        p90_ae=round(s[int(0.9 * (n - 1))], 4) if n else 0.0,
        within_100ms=round(100 * sum(1 for x in ae if x <= 0.1) / n, 2) if n else 0.0,
        within_250ms=round(100 * sum(1 for x in ae if x <= 0.25) / n, 2) if n else 0.0,
        n=n,
    )


def write_report(summary: dict) -> None:
    lines = [
        "# Offset Evaluation (M0)",
        "",
        "**Script:** `workspace/offset_eval.py`",
        "**Data:** `reports/offset_eval_data.json`",
        "",
        "GT: `OFFSET` from `.tja` / unified.jsonl. Audio: first 30s mono @ 22050 Hz.",
        "",
        "## CNN training (abandoned)",
        "",
        "Mel CNN trained on GT offsets did **not** beat simple heuristics",
        "(median AE 0.27s vs first_onset 0.24s). Artifacts removed.",
        "Inference uses **heuristics + Beat This!** only.",
        "",
        "## Results (validation set)",
        "",
        "| Method | MAE (s) | Median AE | P90 AE | <=100ms | <=250ms |",
        "|--------|--------:|----------:|-------:|--------:|--------:|",
    ]
    for m in summary["methods"]:
        lines.append(
            f"| {m['name']} | {m['mae']} | {m['median_ae']} | {m['p90_ae']} | "
            f"{m['within_100ms']}% | {m['within_250ms']}% |"
        )
    lines.extend(
        [
            "",
            "## Inference",
            "",
            "- Default: `predict_offset(path, method=\"heuristic\")` (= first_onset)",
            "- Beat This!: `method=\"beat_this_downbeat\"`",
            "- Target: median AE **< 0.25 s** on val.",
            "",
            "## Worst 5 (heuristic)",
            "",
            "| Song | GT | Pred | Error |",
            "|------|---:|-----:|------:|",
        ]
    )
    for row in summary.get("worst_heuristic", []):
        lines.append(f"| {row['id']} | {row['gt']} | {row['pred']} | {row['err']} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--split", choices=("val", "train", "all"), default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-beat-this", action="store_true")
    args = parser.parse_args()

    split_data = json.loads(SPLIT.read_text(encoding="utf-8"))
    excluded = load_excluded()
    by_id = {r["id"]: r for r in load_records() if r["id"] not in excluded}

    if args.split == "val":
        ids = split_data["val_ids"]
    elif args.split == "train":
        ids = split_data["train_ids"]
    else:
        ids = list(by_id.keys())

    records = [by_id[i] for i in ids if i in by_id]
    if args.limit > 0:
        records = records[: args.limit]

    median_off = float(statistics.median(r["offset"] for r in records))

    errors: dict[str, list[float]] = {
        "heuristic": [],
        "first_onset": [],
        "median": [],
        "phase_search": [],
    }
    if not args.no_beat_this:
        errors["beat_this_downbeat"] = []
        errors["beat_this_phase"] = []

    per_song: list[dict] = []

    print(f"Evaluating {len(records)} songs ({args.split})...")

    for i, rec in enumerate(records):
        gt = float(rec["offset"])
        path = rel_audio_path(rec, _ROOT)
        y, sr = load_mono(path)
        oenv, oenv_times = onset_envelope(y, sr)

        pred_h = heuristic_offset(y, sr, oenv, oenv_times, device=args.device)
        errors["heuristic"].append(pred_h - gt)
        errors["first_onset"].append(first_onset_baseline(oenv, oenv_times) - gt)
        errors["median"].append(median_baseline(median_off) - gt)
        errors["phase_search"].append(
            phase_search_offset(y, sr, oenv, oenv_times)[0] - gt
        )

        if not args.no_beat_this:
            errors["beat_this_downbeat"].append(
                beat_this_downbeat_offset(y, sr, device=args.device) - gt
            )
            errors["beat_this_phase"].append(
                beat_this_phase_search_offset(
                    y, sr, oenv, oenv_times, device=args.device
                )
                - gt
            )

        per_song.append(
            {
                "id": rec["id"],
                "gt": round(gt, 4),
                "pred": round(pred_h, 4),
                "err": round(abs(pred_h - gt), 4),
            }
        )

        if (i + 1) % 25 == 0:
            print(f"  [{i + 1}/{len(records)}]")

    methods = [summarize(k, v) for k, v in errors.items() if v]
    methods.sort(key=lambda m: m.median_ae)

    summary = {
        "split": args.split,
        "n": len(records),
        "gt_offset_median": median_off,
        "cnn_abandoned": True,
        "methods": [m.__dict__ for m in methods],
        "worst_heuristic": sorted(per_song, key=lambda r: r["err"], reverse=True)[:5],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(summary)

    best = methods[0]
    print(
        f"\nBest: {best.name} median={best.median_ae}s MAE={best.mae}s "
        f"<=250ms={best.within_250ms}%"
    )
    print(f"Report: {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
