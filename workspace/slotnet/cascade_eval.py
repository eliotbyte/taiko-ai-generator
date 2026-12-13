#!/usr/bin/env python3
"""Course cascade on the holdout: Oni (and Edit) decoded from audio, then Hard given the decoded
Oni, Normal given the decoded Hard, Easy given the decoded Normal; versus every course decoded on
its own. Reports decoded F1 per course and how nested the courses are (share of a course's hits
that sit on a hit of the next harder course), next to the same share in the GT charts.

    docker compose run --rm train-gpu python workspace/slotnet/cascade_eval.py --ckpt workspace/train/outputs/slotnet/cascade-v1/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import CACHE_DIR, COURSES  # noqa: E402
from slotnet.dataset import HIGHER, SongStore, items_for, load_index, map_by_frame, select  # noqa: E402
from slotnet.evaluate import decode_song, decoded_metrics  # noqa: E402
from slotnet.net import NetConfig, SlotNet  # noqa: E402

ORDER = ("Edit", "Oni", "Hard", "Normal", "Easy")  # every course after the one it looks at


def nested(store: SongStore, key: str, charts: dict[str, np.ndarray], course: str) -> float:
    hi = HIGHER.get(course)
    if hi is None or hi not in charts or course not in charts:
        return float("nan")
    g = store.grid(key)
    lo = np.asarray(charts[course])
    ref = map_by_frame(g[f"{hi}_frames"], np.where(np.isin(charts[hi], (1, 2, 3, 4)), charts[hi], 0), g[f"{course}_frames"])
    hit = np.isin(lo, (1, 2, 3, 4))
    return float((ref[hit] > 0).mean()) if hit.sum() >= 10 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="holdout")
    ap.add_argument("--gogo", default="gt", choices=("gt", "none"))
    ap.add_argument("--modes", default="cascade,independent")
    ap.add_argument("--calib", default="group")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    model = SlotNet(NetConfig.from_dict(ck["net"])).to(device).eval()
    model.load_state_dict(ck["model"])
    store = SongStore(CACHE_DIR)
    store.style_mode, store.style_table = "default", ck.get("style_table", {})
    store.gogo_mode = args.gogo
    rows = select(load_index(CACHE_DIR), args.split)
    if args.limit:
        rows = rows[: args.limit]
    n_courses = model.cfg.n_courses

    report = {}
    for mode in args.modes.split(","):
        per = defaultdict(list)
        nest = defaultdict(list)
        nest_gt = defaultdict(list)
        store.ref_mode = "gt" if mode == "cascade" else "none"
        with torch.no_grad():
            for row in rows:
                items = {COURSES[it.course]: it for it in items_for([row]) if it.course < n_courses}
                store.ref_override.clear()
                dec_all, gt_all = {}, {}
                for name in ORDER:
                    it = items.get(name)
                    if it is None:
                        continue
                    hi = HIGHER.get(name)
                    if mode == "cascade" and hi is not None and hi not in dec_all:
                        store.ref_mode = "none"  # the harder course is missing: decode on its own
                    elif mode == "cascade":
                        store.ref_mode = "gt"
                    dec, _, _ = decode_song(model, store, it, device, calib=args.calib)
                    dec_all[name] = dec
                    gt_all[name] = store.arr(it, "labels")
                    store.ref_override[(row["key"], name)] = dec
                    per[name].append(decoded_metrics(store.arr(it, "labels"), dec, store.arr(it, "pos").astype(np.int64))["f1_dec"])
                for name in dec_all:
                    nest[name].append(nested(store, row["key"], dec_all, name))
                    nest_gt[name].append(nested(store, row["key"], gt_all, name))
        store.ref_override.clear()
        r = {c: {"n": len(v), "f1_dec": float(np.mean(v)), "nested": float(np.nanmean(nest[c])) if nest[c] else None,
                 "nested_gt": float(np.nanmean(nest_gt[c])) if nest_gt[c] else None} for c, v in per.items()}
        allv = [x for v in per.values() for x in v]
        r["all"] = {"n": len(allv), "f1_dec": float(np.mean(allv))}
        report[mode] = r
        print(f"== {mode} ({args.ckpt.parent.name}@{ck.get('step')}, gogo={args.gogo})")
        for c in ("all", *ORDER):
            if c in r:
                x = r[c]
                s = f"  {c:7s} n={x['n']:3d} f1_dec={x['f1_dec']:.3f}"
                if x.get("nested") is not None and not np.isnan(x["nested"]):
                    s += f" nested={x['nested']:.3f} (GT {x['nested_gt']:.3f})"
                print(s, flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
