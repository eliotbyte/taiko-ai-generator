#!/usr/bin/env python3
"""Cache MERT hidden states per song: workspace/cache/mert/<key>.npy, float16 [T75, L, 768].

    docker compose run --rm train-gpu python workspace/slotnet/mert_cache.py --layers 4,6

Time axis is the padded audio of slotnet.data.load_audio (same as mel.npy), at 75 Hz.
Resumable: songs whose file exists are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import MERT_DIR, load_audio, load_records, song_key  # noqa: E402
from slotnet.dataset import load_index  # noqa: E402
from slotnet.mert import MERT_REV, MERT_SR, load_mert, mert_hidden  # noqa: E402


class _Audio(torch.utils.data.Dataset):
    def __init__(self, todo):
        self.todo = todo

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, i):
        key, rec = self.todo[i]
        y, _ = load_audio(rec, sr=MERT_SR)
        return key, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="4,6")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    torch.cuda.set_per_process_memory_fraction(0.9)
    MERT_DIR.mkdir(parents=True, exist_ok=True)
    meta = MERT_DIR / "meta.json"
    if meta.exists():
        old = json.loads(meta.read_text())
        if old["layers"] != layers:
            sys.exit(f"cache has layers {old['layers']}, asked {layers}: use another dir or delete it")
    meta.write_text(json.dumps({"layers": layers, "rev": MERT_REV, "fps": 75.0}))
    recs = {song_key(r): r for r in load_records()}
    rows = load_index()
    todo = [(r["key"], recs[r["key"]]) for r in rows if not (MERT_DIR / f"{r['key']}.npy").exists()]
    print(f"{len(todo)} of {len(rows)} songs to do", flush=True)
    loader = torch.utils.data.DataLoader(_Audio(todo), batch_size=None, num_workers=args.workers, prefetch_factor=4)
    model = load_mert()
    t0 = time.time()
    done = 0
    for n, (key, y) in enumerate(loader):
        out = MERT_DIR / f"{key}.npy"
        h = mert_hidden(model, np.asarray(y), MERT_SR, layers=layers)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, h)
        tmp.replace(out)
        done += 1
        if done % 50 == 0:
            el = time.time() - t0
            print(f"{n + 1}/{len(todo)} {done / el:.2f} songs/s", flush=True)
    print(f"done {done} songs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
