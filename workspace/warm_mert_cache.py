#!/usr/bin/env python3
"""Pre-build per-song MERT tape cache (frozen MERT-v1-95M, overlap stitch)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "workspace") not in sys.path:
    sys.path.insert(0, str(_ROOT / "workspace"))

from train.dataset import load_unified_index  # noqa: E402
from train.mert_cache import load_mert_tape, require_mert_deps, save_mert_tape  # noqa: E402
from train.mert_extract import load_padded_audio_mert, stitch_mert_tape  # noqa: E402
from train.songs import load_holdout_ids, select_m3_songs  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass


def _resolve_song_ids(args: argparse.Namespace, unified: dict[str, dict]) -> list[str]:
    if args.song_id:
        if args.song_id not in unified:
            raise SystemExit(f"song id not in unified.jsonl: {args.song_id!r}")
        return [args.song_id]

    ids: list[str] = []
    if args.all_m3:
        ids.extend(select_m3_songs(split="train"))
        ids.extend(select_m3_songs(split="val"))
        ids.extend(sorted(load_holdout_ids()))
    elif args.split:
        if args.split in ("train", "all"):
            ids.extend(select_m3_songs(split="train"))
        if args.split in ("val", "all"):
            ids.extend(select_m3_songs(split="val"))
        if args.split in ("holdout", "all"):
            ids.extend(sorted(load_holdout_ids()))
    else:
        raise SystemExit("pass --song-id, --all-m3, or --split")

    ids = list(dict.fromkeys(ids))
    if args.limit is not None:
        ids = ids[: args.limit]
    return ids


def main() -> None:
    _configure_stdio()
    ap = argparse.ArgumentParser(description="Warm per-song MERT tape cache")
    ap.add_argument("--song-id", help="single song from unified.jsonl")
    ap.add_argument("--limit", type=int, help="cap number of songs")
    ap.add_argument(
        "--all-m3",
        action="store_true",
        help="all M3 train+val+holdout songs (same pool as warm_chunk_cache)",
    )
    ap.add_argument(
        "--split",
        choices=("train", "val", "holdout", "all"),
        help="M3 split subset (ignored if --song-id or --all-m3)",
    )
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    args = ap.parse_args()

    if not args.song_id and not args.all_m3 and not args.split:
        ap.error("one of --song-id, --all-m3, or --split is required")

    try:
        require_mert_deps()
    except ImportError as exc:
        raise SystemExit(str(exc)) from exc

    import torch

    unified = load_unified_index()
    root = _ROOT
    song_ids = _resolve_song_ids(args, unified)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    from train.mert_extract import _load_mert_model

    print(f"loading MERT on {device} ...", flush=True)
    model, processor = _load_mert_model(device)

    t0 = time.time()
    hit = miss = skip = 0
    for i, sid in enumerate(song_ids):
        if i % 20 == 0:
            print(f"[{i}/{len(song_ids)}] hit={hit} miss={miss}", flush=True)
        rec = unified.get(sid)
        if rec is None:
            skip += 1
            continue
        if not args.force:
            cached = load_mert_tape(sid, rec, root)
            if cached is not None:
                hit += 1
                continue

        audio = root / rec["audio_path"].replace("\\", "/")
        offset = float(rec["offset"])
        y, sr = load_padded_audio_mert(audio, offset)
        tape, times = stitch_mert_tape(
            y, sr, device=device, model=model, processor=processor
        )
        out = save_mert_tape(sid, rec, root, tape, times)
        print(f"  [{i}] frames={len(times)} -> {out.name}", flush=True)
        miss += 1

    print(
        f"done songs={len(song_ids)} hit={hit} miss={miss} skip={skip} "
        f"elapsed={time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
