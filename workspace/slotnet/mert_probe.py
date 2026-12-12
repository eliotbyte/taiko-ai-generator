#!/usr/bin/env python3
"""Which MERT layer knows where taiko notes go? Linear probes per layer vs a mel baseline.

    docker compose run --rm train-gpu python workspace/slotnet/mert_probe.py

On sampled ticks of N train / M val songs: presence (event vs rest, balanced sample) and
colour (DON-ish vs KA-ish on hits). Every probe also gets course and position-in-beat one-hots,
so a layer only scores for what the audio adds. Writes reports/mert_probe.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import COURSES, FPS, ROOT, load_audio, load_records, song_key  # noqa: E402
from slotnet.dataset import SongStore, course_ok, load_index, select  # noqa: E402
from slotnet.mert import MERT_FPS, N_LAYERS, load_mert, mert_hidden  # noqa: E402
from tickchart import C  # noqa: E402

KA = {C["KA"], C["KA_BIG"]}
DON = {C["DON"], C["DON_BIG"]}


def collect(rows, recs, store, model, per_course: int, rng: np.random.Generator):
    feats, mels, side, pres, color = [], [], [], [], []
    for n, r in enumerate(rows):
        rec = recs[r["key"]]
        y, _ = load_audio(rec)
        from slotnet.data import SR

        H = mert_hidden(model, y, SR)  # [T75, 13, 768]
        mel = store.mel(r["key"])
        for ci, c in enumerate(COURSES):
            if not course_ok(r, c):
                continue
            g = store.grid(r["key"])
            fr = g[f"{c}_frames"].astype(np.int64)
            lab = g[f"{c}_labels"].astype(np.int64)
            pos = g[f"{c}_pos"].astype(np.int64)
            ev = np.flatnonzero(lab > 0)
            rest = np.flatnonzero(lab == 0)
            k = min(per_course // 2, len(ev), len(rest))
            idx = np.concatenate([rng.choice(ev, k, replace=False), rng.choice(rest, k, replace=False)])
            mi = np.clip(np.round(fr[idx] / FPS * MERT_FPS).astype(np.int64), 0, len(H) - 1)
            feats.append(H[mi])
            mf = np.clip(fr[idx][:, None] + np.arange(-2, 3)[None], 0, len(mel) - 1)
            mels.append(np.asarray(mel[mf], dtype=np.float16).reshape(len(idx), -1))
            oh = np.zeros((len(idx), 4 + 12), np.float32)
            oh[:, ci] = 1
            oh[np.arange(len(idx)), 4 + pos[idx]] = 1
            side.append(oh)
            pres.append((lab[idx] > 0).astype(np.float32))
            col = np.full(len(idx), -1.0, np.float32)
            col[np.isin(lab[idx], list(DON))] = 0
            col[np.isin(lab[idx], list(KA))] = 1
            color.append(col)
        print(f"  {n + 1}/{len(rows)} {r['id']}", flush=True)
    cat = lambda a: np.concatenate(a)  # noqa: E731
    return cat(feats), cat(mels), cat(side), cat(pres), cat(color)


def probe(xtr, ytr, xva, yva, device="cuda", epochs=400, wd=1e-4):
    xtr = torch.tensor(xtr, device=device, dtype=torch.float32)
    xva = torch.tensor(xva, device=device, dtype=torch.float32)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-5
    xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    ytr = torch.tensor(ytr, device=device)
    lin = torch.nn.Linear(xtr.shape[1], 1).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(xtr)[:, 0], ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = torch.sigmoid(lin(xva)[:, 0]).cpu().numpy()
    acc = float(((p > 0.5) == (yva > 0.5)).mean())
    order = np.argsort(-p)
    y = yva[order]
    ap = float((np.cumsum(y) / np.arange(1, len(y) + 1))[y > 0].mean())
    return {"acc": round(acc, 4), "ap": round(ap, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-val", type=int, default=60)
    ap.add_argument("--per-course", type=int, default=400)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.9)
    rows = load_index()
    recs = {song_key(r): r for r in load_records()}
    rnd = random.Random(0)
    tr = rnd.sample(select(rows, "train"), args.n_train)
    va = rnd.sample(select(rows, "val"), args.n_val)
    store = SongStore()
    model = load_mert()
    rng = np.random.default_rng(0)
    print("collect train", flush=True)
    Ftr, Mtr, Str, Ptr, Ctr = collect(tr, recs, store, model, args.per_course, rng)
    print("collect val", flush=True)
    Fva, Mva, Sva, Pva, Cva = collect(va, recs, store, model, args.per_course, rng)
    del model
    torch.cuda.empty_cache()
    res = {"n_train_ticks": int(len(Ptr)), "n_val_ticks": int(len(Pva))}
    ctr, cva = Ctr >= 0, Cva >= 0

    def run(name, xtr, xva):
        r = {
            "presence": probe(np.hstack([xtr, Str]), Ptr, np.hstack([xva, Sva]), Pva),
            "color": probe(np.hstack([xtr, Str])[ctr], Ctr[ctr], np.hstack([xva, Sva])[cva], Cva[cva]),
        }
        res[name] = r
        print(f"{name:10s} presence {r['presence']}  color {r['color']}", flush=True)

    run("side_only", np.zeros((len(Ptr), 1), np.float32), np.zeros((len(Pva), 1), np.float32))
    run("mel_5f", Mtr.astype(np.float32), Mva.astype(np.float32))
    for layer in range(N_LAYERS):
        run(f"mert_L{layer}", Ftr[:, layer].astype(np.float32), Fva[:, layer].astype(np.float32))
    run("mert_mean", Ftr.astype(np.float32).mean(1), Fva.astype(np.float32).mean(1))
    out = ROOT / "reports" / "mert_probe.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
