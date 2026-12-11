#!/usr/bin/env python3
"""
Per-chunk section labels via RMS energy heuristic (aligned with genre_chunks grid).

Output: workspace/data/section_chunks.jsonl (one JSON line per song).

Usage:
  python workspace/build_section_chunks.py --limit 10
  python workspace/build_section_chunks.py --resume
  docker compose run --rm genre-chunks python workspace/build_section_chunks.py --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_WORKSPACE = _ROOT / "workspace"
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from preprocess.audio_feats import rel_audio_path  # noqa: E402
from preprocess.chart_chunks import BEATS_PER_CHUNK  # noqa: E402
from preprocess.section_energy import (  # noqa: E402
    SECTION_LABELS,
    section_chunks_for_audio,
)

UNIFIED = _WORKSPACE / "data" / "unified.jsonl"
OUT = _WORKSPACE / "data" / "section_chunks.jsonl"
STATS = _ROOT / "reports" / "section_chunks_stats.json"
BACKEND = "energy_heuristic_v1"


def shard_out_path(shard: int, num_shards: int) -> Path:
    if num_shards <= 1:
        return OUT
    return OUT.with_name(f"section_chunks.shard{shard}.jsonl")


def all_out_paths() -> list[Path]:
    paths = [OUT]
    paths.extend(sorted(OUT.parent.glob("section_chunks.shard*.jsonl")))
    return paths


def load_done_ids() -> set[str]:
    done: set[str] = set()
    for path in all_out_paths():
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("backend") == BACKEND:
                    done.add(row["id"])
    return done


def merge_shards() -> int:
    seen: set[str] = set()
    rows: list[dict] = []
    for path in all_out_paths():
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("backend") != BACKEND:
                    continue
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                rows.append(row)
    rows.sort(key=lambda r: r["id"])
    OUT.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    print(f"Merged {len(rows)} songs -> {OUT}", flush=True)
    return len(rows)


def load_unified() -> list[dict]:
    rows = []
    with UNIFIED.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def process_song(rec: dict) -> dict:
    path = rel_audio_path(rec, _ROOT)
    duration = float(rec.get("duration_sec") or 0.0)
    chunks = section_chunks_for_audio(
        path,
        duration_sec=duration,
        offset=float(rec["offset"]),
        bpm=float(rec["bpm"]),
        beats_per_chunk=BEATS_PER_CHUNK,
    )
    if not duration and chunks:
        duration = chunks[-1]["t_end"]

    return {
        "schema_version": 1,
        "id": rec["id"],
        "audio_path": rec["audio_path"],
        "bpm": rec["bpm"],
        "offset": rec["offset"],
        "duration_sec": round(duration, 3),
        "has_bpmchange": rec.get("has_bpmchange", False),
        "backend": BACKEND,
        "section_labels": list(SECTION_LABELS),
        "beats_per_chunk": BEATS_PER_CHUNK,
        "n_chunks": len(chunks),
        "chunks": chunks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--split", choices=("all", "train", "val"), default="all")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()

    if args.merge_shards:
        n = merge_shards()
        return 0 if n > 0 else 1

    out_path = shard_out_path(args.shard, args.num_shards)
    records = load_unified()
    if args.split != "all":
        split_data = json.loads(
            (_WORKSPACE / "data" / "split.json").read_text(encoding="utf-8")
        )
        allowed = set(split_data[f"{args.split}_ids"])
        records = [r for r in records if r["id"] in allowed]

    done = load_done_ids() if args.resume else set()
    if args.limit > 0:
        records = [r for r in records if r["id"] not in done][: args.limit]
    elif args.num_shards > 1:
        records = [
            r
            for i, r in enumerate(records)
            if i % args.num_shards == args.shard and r["id"] not in done
        ]
    else:
        records = [r for r in records if r["id"] not in done]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok = n_skip = n_fail = 0
    mode = "a" if args.resume and out_path.is_file() else "w"

    with out_path.open(mode, encoding="utf-8") as out_f:
        for rec in records:
            sid = rec["id"]
            if sid in done:
                n_skip += 1
                continue
            try:
                row = process_song(rec)
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                n_ok += 1
                if (n_ok + n_fail) % 50 == 0:
                    print(f"  [{n_ok + n_fail}] done", flush=True)
            except Exception as e:
                n_fail += 1
                print(f"FAIL id={sid!r}: {e}", file=sys.stderr, flush=True)

    elapsed = time.time() - t0
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(
        json.dumps(
            {
                "backend": BACKEND,
                "n_ok": n_ok,
                "n_skip": n_skip,
                "n_fail": n_fail,
                "elapsed_sec": round(elapsed, 1),
                "output": str(out_path.relative_to(_ROOT)).replace("\\", "/"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Done: ok={n_ok} skip={n_skip} fail={n_fail} "
        f"elapsed={elapsed:.0f}s -> {out_path}",
        flush=True,
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
