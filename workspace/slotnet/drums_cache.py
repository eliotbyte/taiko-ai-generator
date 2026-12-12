#!/usr/bin/env python3
"""Drum stem (Demucs htdemucs) as log-mel on the mel.npy frame grid:
workspace/cache/drums/<key>.npy, float16 [T, 80], same T and padding as slotnet3/<key>/mel.npy.

    docker compose run --rm train-gpu python workspace/slotnet/drums_cache.py [--subset probe]

--subset probe: only the 160 train + 60 val songs that mert_probe.py samples. Resumable.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import DRUMS_DIR, SR, _WS, load_records, log_mel, offset_pad, song_key  # noqa: E402
from slotnet.dataset import SongStore, load_index, select  # noqa: E402

DEMUCS_SR = 44100


class _Audio(torch.utils.data.Dataset):
    def __init__(self, todo):
        self.todo = todo

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, i):
        import librosa

        key, rec = self.todo[i]
        y, sr = librosa.load(Path(_WS.parent) / rec["audio_path"], sr=DEMUCS_SR, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y])
        return key, y


def probe_rows(rows, n_train=160, n_val=60):
    rnd = random.Random(0)
    return rnd.sample(select(rows, "train"), n_train) + rnd.sample(select(rows, "val"), n_val)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="all", choices=("all", "probe"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    torch.hub.set_dir(str(_WS / "cache" / "torch_hub"))
    torch.cuda.set_per_process_memory_fraction(0.9)
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    import librosa

    DRUMS_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_index()
    if args.subset == "probe":
        rows = probe_rows(rows)
    recs = {song_key(r): r for r in load_records()}
    store = SongStore()
    todo = [(r["key"], recs[r["key"]]) for r in rows if not (DRUMS_DIR / f"{r['key']}.npy").exists()]
    print(f"{len(todo)} of {len(rows)} songs to do", flush=True)
    model = get_model("htdemucs").cuda().eval()
    di = model.sources.index("drums")
    loader = torch.utils.data.DataLoader(_Audio(todo), batch_size=None, num_workers=args.workers, prefetch_factor=2)
    t0 = time.time()
    for n, (key, y) in enumerate(loader):
        x = torch.as_tensor(y, dtype=torch.float32)
        ref = x.mean(0)
        mu, sd = ref.mean(), ref.std() + 1e-8
        with torch.no_grad():
            src = apply_model(model, ((x - mu) / sd)[None], device="cuda", shifts=0, split=True, overlap=0.1, progress=False)
        drums = (src[0, di] * sd + mu).mean(0).cpu().numpy()
        d = librosa.resample(drums, orig_sr=DEMUCS_SR, target_sr=SR)
        pad = offset_pad(float(recs[key]["offset"]))  # same padding rule as mel.npy
        if pad > 0:
            d = np.concatenate([np.zeros(int(round(pad * SR)), dtype=d.dtype), d])
        m = log_mel(d)
        t = len(store.mel(key))
        m = m[:t] if len(m) >= t else np.pad(m, ((0, t - len(m)), (0, 0)), constant_values=m.min())
        out = DRUMS_DIR / f"{key}.npy"
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, m.astype(np.float16))
        tmp.replace(out)
        if (n + 1) % 25 == 0:
            print(f"{n + 1}/{len(todo)} {(n + 1) / (time.time() - t0):.2f} songs/s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
