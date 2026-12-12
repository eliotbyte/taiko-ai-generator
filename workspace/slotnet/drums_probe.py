#!/usr/bin/env python3
"""Does the Demucs drum stem tell DON from KA? Linear probes: mel vs drums vs both, ±2 frames,
with course + position one-hots, on the mert_probe song sample. Writes reports/drums_probe.json.

    docker compose run --rm train-gpu python workspace/slotnet/drums_probe.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import COURSES, DRUMS_DIR, ROOT  # noqa: E402
from slotnet.dataset import SongStore, course_ok, load_index, select  # noqa: E402
from slotnet.drums_cache import probe_rows  # noqa: E402
from slotnet.mert_probe import probe  # noqa: E402


def collect(rows, store, per_course=200, seed=0):
    rng = np.random.default_rng(seed)
    M, D, S, P, Cc = [], [], [], [], []
    for r in rows:
        mel = store.mel(r["key"])
        dr = np.load(DRUMS_DIR / f"{r['key']}.npy", mmap_mode="r")
        g = store.grid(r["key"])
        for ci, c in enumerate(COURSES):
            if not course_ok(r, c):
                continue
            fr = g[f"{c}_frames"].astype(np.int64)
            lab = g[f"{c}_labels"].astype(np.int64)
            pos = g[f"{c}_pos"].astype(np.int64)
            ev, rest = np.flatnonzero(lab > 0), np.flatnonzero(lab == 0)
            k = min(per_course // 2, len(ev), len(rest))
            idx = np.concatenate([rng.choice(ev, k, replace=False), rng.choice(rest, k, replace=False)])
            mf = np.clip(fr[idx][:, None] + np.arange(-2, 3)[None], 0, len(mel) - 1)
            M.append(np.asarray(mel[mf], np.float32).reshape(len(idx), -1))
            D.append(np.asarray(dr[mf], np.float32).reshape(len(idx), -1))
            oh = np.zeros((len(idx), 16), np.float32)
            oh[:, ci] = 1
            oh[np.arange(len(idx)), 4 + pos[idx]] = 1
            S.append(oh)
            P.append((lab[idx] > 0).astype(np.float32))
            col = np.full(len(idx), -1.0, np.float32)
            col[np.isin(lab[idx], (1, 3))] = 0
            col[np.isin(lab[idx], (2, 4))] = 1
            Cc.append(col)
    return [np.concatenate(a) for a in (M, D, S, P, Cc)]


def main() -> None:
    rows = load_index()
    sample = probe_rows(rows)
    val_keys = {r["key"] for r in select(rows, "val")}
    tr = [r for r in sample if r["key"] not in val_keys]
    va = [r for r in sample if r["key"] in val_keys]
    store = SongStore()
    Mtr, Dtr, Str, Ptr, Ctr = collect(tr, store)
    Mva, Dva, Sva, Pva, Cva = collect(va, store, seed=1)
    ct, cv = Ctr >= 0, Cva >= 0
    res = {}
    for name, xtr, xva in (
        ("side_only", np.zeros((len(Ptr), 1), np.float32), np.zeros((len(Pva), 1), np.float32)),
        ("mel", Mtr, Mva),
        ("drums", Dtr, Dva),
        ("mel+drums", np.hstack([Mtr, Dtr]), np.hstack([Mva, Dva])),
    ):
        a, b = np.hstack([xtr, Str]), np.hstack([xva, Sva])
        res[name] = {"presence": probe(a, Ptr, b, Pva), "color": probe(a[ct], Ctr[ct], b[cv], Cva[cv])}
        print(f"{name:10s} {res[name]}", flush=True)
    (ROOT / "reports" / "drums_probe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
