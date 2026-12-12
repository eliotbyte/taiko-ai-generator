#!/usr/bin/env python3
"""Where does the decoded chart differ from GT? (val subset, same as train.py)

    docker compose run --rm train-gpu python workspace/slotnet/error_analysis.py --ckpt .../best.pt

Per course: recall/precision by position in beat (on-beat, 8th, 16th, triplet, other),
false positives split into near misses (GT note within ±3 ticks = within a 16th) vs spurious,
misses split the same way, and note-density per 4-beat window (pred vs GT correlation).
Writes reports/slotnet_errors_<run>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import MERT_DIR, CACHE_DIR, COURSES, ROOT  # noqa: E402
from slotnet.dataset import SongStore, items_for, load_index, select  # noqa: E402
from slotnet.evaluate import decode_song  # noqa: E402
from slotnet.net import NetConfig, SlotNet  # noqa: E402

GROUPS = {"beat": {0}, "8th": {6}, "16th": {3, 9}, "triplet": {4, 8}, "other": {1, 2, 5, 7, 10, 11}}


def _near(mask: np.ndarray, r: int = 3) -> np.ndarray:
    out = mask.copy()
    for d in range(1, r + 1):
        out[d:] |= mask[:-d]
        out[:-d] |= mask[d:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--val-songs", type=int, default=60)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    model = SlotNet(NetConfig.from_dict(ck["net"])).to(device).eval()
    model.load_state_dict(ck["model"])
    store = SongStore(CACHE_DIR, MERT_DIR if model.cfg.mert_layers else None)
    rows = select(load_index(CACHE_DIR), "val")
    random.Random(0).shuffle(rows)
    items = items_for(rows[: args.val_songs])

    acc: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    dens_corr = defaultdict(list)
    for it in items:
        lab = store.arr(it, "labels").astype(np.int64)
        pos = store.arr(it, "pos").astype(np.int64)
        dec, _, _ = decode_song(model, store, it, device)
        valid = lab >= 0
        gt, pr = (lab > 0) & valid, (dec > 0) & valid
        c = COURSES[it.course]
        a = acc[c]
        for g, ps in GROUPS.items():
            m = np.isin(pos, list(ps))
            a[f"gt_{g}"] += (gt & m).sum()
            a[f"pr_{g}"] += (pr & m).sum()
            a[f"tp_{g}"] += (gt & pr & m).sum()
        fp, fn = pr & ~gt, gt & ~pr
        a["fp_near"] += (fp & _near(gt)).sum()
        a["fp_far"] += (fp & ~_near(gt)).sum()
        a["fn_near"] += (fn & _near(pr)).sum()
        a["fn_far"] += (fn & ~_near(pr)).sum()
        a["gt"] += gt.sum()
        a["pr"] += pr.sum()
        # density per 4 beats (48 ticks)
        n = len(lab) // 48 * 48
        if n >= 48 * 8:
            g4 = gt[:n].reshape(-1, 48).sum(1)
            p4 = pr[:n].reshape(-1, 48).sum(1)
            if g4.std() > 0 and p4.std() > 0:
                dens_corr[c].append(float(np.corrcoef(g4, p4)[0, 1]))

    report = {}
    for c in COURSES:
        a = acc[c]
        if not a:
            continue
        r = {"gt": int(a["gt"]), "pred": int(a["pr"])}
        for g in GROUPS:
            r[g] = {
                "gt_share": round(a[f"gt_{g}"] / max(a["gt"], 1), 3),
                "pred_share": round(a[f"pr_{g}"] / max(a["pr"], 1), 3),
                "recall": round(a[f"tp_{g}"] / max(a[f"gt_{g}"], 1), 3),
                "precision": round(a[f"tp_{g}"] / max(a[f"pr_{g}"], 1), 3),
            }
        fp = a["fp_near"] + a["fp_far"]
        fn = a["fn_near"] + a["fn_far"]
        r["fp_near_share"] = round(a["fp_near"] / max(fp, 1), 3)
        r["fn_near_share"] = round(a["fn_near"] / max(fn, 1), 3)
        r["density_corr_4beats"] = round(float(np.mean(dens_corr[c])), 3) if dens_corr[c] else None
        report[c] = r
        print(c, json.dumps(r), flush=True)
    out = ROOT / "reports" / f"slotnet_errors_{args.ckpt.parent.name}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
