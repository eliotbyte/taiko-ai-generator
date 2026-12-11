#!/usr/bin/env python3
"""Pre-build per-song chunk cache (run once, ~same time as first dataset build)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "workspace") not in sys.path:
    sys.path.insert(0, str(_ROOT / "workspace"))

from train.chunk_cache import load_cached, save_cached  # noqa: E402
from train.constants import STAGES  # noqa: E402
from train.context import ContextIndex  # noqa: E402
from train.dataset import build_song_chunk_samples, load_unified_index  # noqa: E402
from train.songs import load_holdout_ids, select_m3_songs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Warm per-song chunk cache")
    ap.add_argument("--split", choices=("train", "val", "holdout", "all"), default="all")
    ap.add_argument("--mel-frames", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    args = ap.parse_args()

    unified = load_unified_index()
    ctx = ContextIndex()
    root = _ROOT

    ids: list[str] = []
    if args.split in ("train", "all"):
        ids.extend(select_m3_songs(split="train"))
    if args.split in ("val", "all"):
        ids.extend(select_m3_songs(split="val"))
    if args.split in ("holdout", "all"):
        ids.extend(sorted(load_holdout_ids()))
    ids = list(dict.fromkeys(ids))

    t0 = time.time()
    hit = miss = skip = 0
    for i, sid in enumerate(ids):
        if i % 100 == 0:
            print(f"[{i}/{len(ids)}] hit={hit} miss={miss}", flush=True)
        rec = unified.get(sid)
        if rec is None:
            skip += 1
            continue
        if not args.force:
            cached = load_cached(
                sid, rec, root, stages=STAGES, mel_frames=args.mel_frames
            )
            if cached is not None:
                hit += 1
                continue
        samples = build_song_chunk_samples(
            rec, root, stages=STAGES, mel_frames=args.mel_frames, ctx=ctx
        )
        save_cached(
            sid, rec, root, samples, stages=STAGES, mel_frames=args.mel_frames
        )
        miss += 1

    print(
        f"done songs={len(ids)} hit={hit} miss={miss} skip={skip} "
        f"elapsed={time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
