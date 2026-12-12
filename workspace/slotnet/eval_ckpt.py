#!/usr/bin/env python3
"""Evaluate a saved checkpoint on val (same 60-song subset as train.py) or holdout.

    docker compose run --rm train-gpu python workspace/slotnet/eval_ckpt.py --ckpt workspace/train/outputs/slotnet/<run>/best.pt --split val
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet import evaluate as ev  # noqa: E402
from slotnet.data import MERT_DIR, CACHE_DIR, COURSES  # noqa: E402
from slotnet.dataset import STYLE_NAMES, SongStore, items_for, load_index, select  # noqa: E402
from slotnet.net import NetConfig, SlotNet  # noqa: E402
from slotnet.train import fmt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=("val", "holdout", "golden"))
    ap.add_argument("--val-songs", type=int, default=60)
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--n-iter", type=int, default=8)
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--style", default="default", choices=("default", "oracle", "none"), help="style-conditioned models: course+level defaults, GT chart stats, or unknown")
    ap.add_argument("--style-set", default="", help="override style knobs for every course, e.g. ka_share=0.4,sixteenth_share=0.2")
    ap.add_argument("--calib", default="global", choices=("global", "group", "block"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    model = SlotNet(NetConfig.from_dict(ck["net"])).to(device)
    model.load_state_dict(ck["model"])
    rows = load_index(CACHE_DIR)
    store = SongStore(CACHE_DIR, MERT_DIR if model.cfg.mert_layers else None)
    store.style_mode, store.style_table = args.style, ck.get("style_table", {})
    for kv in filter(None, args.style_set.split(",")):
        name, val = kv.split("=")
        j = STYLE_NAMES.index(name)
        for v in store.style_table.values():
            v[j] = float(val)
    sel = select(rows, args.split)
    if args.split == "val":
        random.Random(0).shuffle(sel)
        sel = sel[: args.val_songs]
    items = items_for(sel)
    prior = ev.PriorBaseline(store, items_for(select(rows, "train")))

    orig = ev.decode_song

    def patched(*a, **k):
        return orig(*a, **k, calibrate=not args.no_calibrate, n_iter=args.n_iter, hybrid=not args.no_hybrid, temperature=args.temperature, calib=args.calib)

    ev.decode_song = patched
    res = ev.evaluate(model, store, items, device, prior)
    tag = f"{args.split} {args.ckpt.parent.name}@{ck.get('step')} cal={not args.no_calibrate} it={args.n_iter} hybrid={not args.no_hybrid} T={args.temperature} calib={args.calib}"
    for c in ("all", *COURSES):
        if c in res["model"]:
            print(fmt(tag, res, c), flush=True)
    if args.out:
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
