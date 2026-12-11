#!/usr/bin/env python3
"""
Build per-chunk genre/style tags for training (Essentia MusiCNN / MSD).

Same model family as Essentia.js real-time browser demos.
One JSON line per song in workspace/data/genre_chunks.jsonl.

Usage:
  python workspace/build_genre_chunks.py --limit 10
  python workspace/build_genre_chunks.py --resume
  docker compose run --rm genre-chunks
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
from preprocess.chart_chunks import BEATS_PER_CHUNK, beat_chunks  # noqa: E402
from preprocess.musicnn_tagger import (  # noqa: E402
    framewise_tagging,
    top32_vector_in_window,
    top_tags_in_window,
)

UNIFIED = _WORKSPACE / "data" / "unified.jsonl"
OUT = _WORKSPACE / "data" / "genre_chunks.jsonl"
STATS = _ROOT / "reports" / "genre_chunks_stats.json"
BACKEND = "essentia_msd_musicnn"


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def log_fail(song_id: str, err: BaseException) -> None:
    safe_id = song_id.encode("unicode_escape").decode("ascii")
    print(f"FAIL id={safe_id}: {err}", file=sys.stderr, flush=True)


def shard_out_path(shard: int, num_shards: int) -> Path:
    if num_shards <= 1:
        return OUT
    return OUT.with_name(f"genre_chunks.shard{shard}.jsonl")


def all_out_paths() -> list[Path]:
    paths = [OUT]
    paths.extend(sorted(OUT.parent.glob("genre_chunks.shard*.jsonl")))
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
    frame_scores, frame_times = framewise_tagging(path)
    duration = float(rec.get("duration_sec") or frame_times[-1] + 1.0)
    max_t = min(duration, float(frame_times[-1]) + 1.0)

    chunks = beat_chunks(
        duration_sec=max_t,
        offset=float(rec["offset"]),
        bpm=float(rec["bpm"]),
    )

    for ch in chunks:
        ch["top3"] = top_tags_in_window(
            frame_scores, frame_times, ch["t_start"], ch["t_end"], top_k=3
        )
        ch["style_top32"] = top32_vector_in_window(
            frame_scores, frame_times, ch["t_start"], ch["t_end"]
        )

    return {
        "schema_version": 2,
        "id": rec["id"],
        "audio_path": rec["audio_path"],
        "bpm": rec["bpm"],
        "offset": rec["offset"],
        "duration_sec": round(duration, 3),
        "has_bpmchange": rec.get("has_bpmchange", False),
        "backend": BACKEND,
        "beats_per_chunk": BEATS_PER_CHUNK,
        "n_chunks": len(chunks),
        "chunks": chunks,
    }


def write_stats(
    out_path: Path,
    n_ok: int,
    n_skip: int,
    n_fail: int,
    elapsed: float,
    *,
    shard: int | None = None,
) -> None:
    STATS.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": BACKEND,
        "n_ok": n_ok,
        "n_skip": n_skip,
        "n_fail": n_fail,
        "elapsed_sec": round(elapsed, 1),
        "output": str(out_path.relative_to(_ROOT)).replace("\\", "/"),
    }
    if shard is not None:
        payload["shard"] = shard
    STATS.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--split", choices=("all", "train", "val"), default="all")
    parser.add_argument("--shard", type=int, default=0, help="shard index (0..num-shards-1)")
    parser.add_argument("--num-shards", type=int, default=1, help="parallel workers")
    parser.add_argument("--merge-shards", action="store_true", help="merge shard files into genre_chunks.jsonl")
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="UTF-8 file with song ids to process (one per line)",
    )
    args = parser.parse_args()

    configure_stdio()

    if args.merge_shards:
        n = merge_shards()
        return 0 if n > 0 else 1

    out_path = shard_out_path(args.shard, args.num_shards)

    records = load_unified()
    if args.ids_file is not None:
        wanted = {
            line.strip()
            for line in args.ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        records = [r for r in records if r["id"] in wanted]
    if args.split != "all":
        split_data = json.loads(
            (_WORKSPACE / "data" / "split.json").read_text(encoding="utf-8")
        )
        allowed = set(split_data[f"{args.split}_ids"])
        records = [r for r in records if r["id"] in allowed]

    done = load_done_ids() if args.resume else set()
    if not args.resume:
        done = set()

    if args.limit > 0:
        records = [r for r in records if r["id"] not in done][: args.limit]
    elif args.num_shards > 1:
        records = [
            r
            for i, r in enumerate(records)
            if i % args.num_shards == args.shard and r["id"] not in done
        ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok = n_skip = n_fail = 0

    shard_mode = "a" if args.resume and out_path.is_file() else "w"
    with out_path.open(shard_mode, encoding="utf-8") as out_f:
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
                if (n_ok + n_fail) % 10 == 0:
                    print(f"  [{n_ok + n_fail}] done", flush=True)
            except Exception as e:
                n_fail += 1
                log_fail(sid, e)

    elapsed = time.time() - t0
    write_stats(
        out_path, n_ok, n_skip, n_fail, elapsed,
        shard=args.shard if args.num_shards > 1 else None,
    )
    print(
        f"Done: ok={n_ok} skip={n_skip} fail={n_fail} "
        f"elapsed={elapsed:.0f}s -> {out_path}",
        flush=True,
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
