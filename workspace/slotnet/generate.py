#!/usr/bin/env python3
"""Generate charts for held-out songs and write them for the player (player/, `npm run dev`).

    docker compose run --rm train-gpu python workspace/slotnet/generate.py --ckpt workspace/train/outputs/slotnet/<run>/best.pt

The tempo map (measures, BPM changes, GOGO, SCROLL) is taken from the song's TJA; the notes on
it are the model's (iterative decoding, density from the model itself). GT and prediction are
both written by tickchart.to_tja, so the player compares like with like.

Output: workspace/train/outputs/slotnet/golden/{manifest.json, <key>.gt.tja, <key>.pred.tja}
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import MERT_DIR, CACHE_DIR, COURSES, ROOT, course_charts, load_records, song_key  # noqa: E402
from slotnet.dataset import STYLE_NAMES, SongStore, course_ok, items_for, load_index, select  # noqa: E402
from slotnet.evaluate import decode_song  # noqa: E402
from slotnet.net import NetConfig, SlotNet  # noqa: E402
from tickchart import C, TickChart, to_tja  # noqa: E402

OUT = ROOT / "workspace" / "train" / "outputs" / "slotnet" / "golden"
_SUSTAIN = {C["ROLL"], C["ROLL_BIG"], C["BALLOON"], C["BALLOON_BIG"]}
_BALLOONS = {C["BALLOON"], C["BALLOON_BIG"]}


def _as_hit(c: int) -> int:
    return C["DON_BIG"] if c in (C["ROLL_BIG"], C["BALLOON_BIG"]) else C["DON"]


def make_playable(labels: np.ndarray, ticks_per_beat: int = 12, max_roll_beats: float = 8.0,
                  gap_beats: float = 0.5) -> np.ndarray:
    """Valid TJA note stream shaped like human charts:
    - every roll/balloon is closed by an END; stray ENDs are dropped;
    - notes the model put inside a roll it closes later itself are dropped (the roll wins);
    - otherwise the roll ends gap_beats before the next note (in GT 99% of rolls leave at least
      half a beat free after the END); a roll that would get shorter than that becomes a hit;
    - a roll without an END is closed after one beat (or max_roll_beats if the next note is far)."""
    out = labels.astype(np.int8).copy()
    tpb = ticks_per_beat
    gap = int(round(gap_beats * tpb))
    max_len = int(max_roll_beats * tpb)
    ev = [i for i in range(len(out)) if out[i] > 0]

    def close(h: int, nxt: int | None) -> None:
        """Close the roll opened at h given the next note at nxt (None = end of chart)."""
        end = min(h + max_len, len(out) - 1) if nxt is None else min(h + max_len, nxt - gap)
        if nxt is None:
            end = min(end, h + tpb)
        if end - h >= gap:
            out[end] = C["END"]
        else:
            out[h] = _as_hit(int(out[h]))

    k = 0
    while k < len(ev):
        i = ev[k]
        c = int(out[i])
        if c == C["END"]:
            out[i] = 0  # an END with no open roll
            k += 1
            continue
        if c not in _SUSTAIN:
            k += 1
            continue
        # roll opened at i: the model's own END, if any, before the next roll head and within reach
        m = k + 1
        end_k = None
        while m < len(ev) and ev[m] - i <= max_len and int(out[ev[m]]) not in _SUSTAIN:
            if int(out[ev[m]]) == C["END"]:
                end_k = m
                break
            m += 1
        if end_k is not None:
            for q in range(k + 1, end_k):  # notes inside the roll
                out[ev[q]] = 0
            e = ev[end_k]
            nxt = next((ev[q] for q in range(end_k + 1, len(ev)) if out[ev[q]] > 0 and out[ev[q]] != C["END"]), None)
            if nxt is not None and nxt - e < gap:  # keep a free half beat after the roll
                out[e] = 0
                close(i, nxt)
            k = end_k + 1
        else:
            nxt = ev[k + 1] if k + 1 < len(ev) else None
            close(i, nxt)
            k += 1
    return out


_ROLLS = {C["ROLL"], C["ROLL_BIG"]}


def consolidate_sustains(labels: np.ndarray, ticks_per_beat: int = 12, max_gap_beats: float = 1.0,
                         min_beats: float = 0.5) -> np.ndarray:
    """On a playable stream: glue a roll/balloon that the model split into fragments
    (head…END head…END of the same family, gap ≤ max_gap_beats, nothing in between) into one
    span, and turn spans shorter than min_beats into a plain hit."""
    out = labels.copy()
    ev = [i for i in range(len(out)) if out[i] > 0]
    n = 0
    while n < len(ev):
        i = ev[n]
        if out[i] not in _SUSTAIN or n + 1 >= len(ev) or out[ev[n + 1]] != C["END"]:
            n += 1
            continue
        fam = _ROLLS if out[i] in _ROLLS else _BALLOONS
        m = n + 1  # index into ev of the current END
        while (m + 2 < len(ev) and out[ev[m + 1]] in fam and out[ev[m + 2]] == C["END"]
               and ev[m + 1] - ev[m] <= max_gap_beats * ticks_per_beat):
            out[ev[m]] = 0
            out[ev[m + 1]] = 0
            m += 2
        j = ev[m]
        if j - i < min_beats * ticks_per_beat:
            big = out[i] in (C["ROLL_BIG"], C["BALLOON_BIG"])
            out[i] = C["DON_BIG"] if big else C["DON"]
            out[j] = 0
        n = m + 1
    return out


def balloon_counts(labels: np.ndarray, ticks_per_beat: int = 12) -> list[int]:
    """Hits per balloon: ~4 per beat of duration, at least 5."""
    counts = []
    open_at = -1
    for i, c in enumerate(labels):
        if c in _BALLOONS:
            open_at = i
        elif c == C["END"] and open_at >= 0 and labels[open_at] in _BALLOONS:
            counts.append(max(5, int(round(4 * (i - open_at) / ticks_per_beat))))
            open_at = -1
        elif c == C["END"]:
            open_at = -1
    return counts


def join_courses(texts: list[str]) -> str:
    """to_tja writes one course per text with its own header; keep the first header."""
    head = texts[0].split("COURSE:", 1)[0]
    return head + "".join("COURSE:" + t.split("COURSE:", 1)[1] + "\n" for t in texts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="holdout", choices=("holdout", "golden", "val"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--style", default="default", choices=("default", "oracle", "none"), help="style-conditioned models: course+level defaults, GT chart stats, or unknown")
    ap.add_argument("--style-set", default="", help="override style knobs for every course, e.g. ka_share=0.4,sixteenth_share=0.2")
    ap.add_argument("--calib", default="group", choices=("global", "group", "block"), help="group: on/off-beat mix like GT (posTV 0.07 vs 0.13), F1 -0.02")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    model = SlotNet(NetConfig.from_dict(ck["net"])).to(device).eval()
    model.load_state_dict(ck["model"])
    store = SongStore(CACHE_DIR, MERT_DIR if model.cfg.mert_layers else None)
    store.style_mode, store.style_table = args.style, ck.get("style_table", {})
    for kv in filter(None, args.style_set.split(",")):
        name, val = kv.split("=")
        j = STYLE_NAMES.index(name)
        for v in store.style_table.values():
            v[j] = float(val)
    rows = select(load_index(CACHE_DIR), args.split)
    if args.limit:
        rows = rows[: args.limit]
    recs = {song_key(r): r for r in load_records()}
    args.out.mkdir(parents=True, exist_ok=True)

    manifest, stats = [], []
    for row in rows:
        rec = recs[row["key"]]
        charts = course_charts(rec)
        items = {COURSES[it.course]: it for it in items_for([row])}
        gt_texts, pred_texts = [], []
        for name in COURSES:
            if name not in charts or name not in items or not course_ok(row, name):
                continue
            tc = charts[name]
            dec, _, _ = decode_song(model, store, items[name], device, calib=args.calib)
            lab = consolidate_sustains(make_playable(np.where(dec > 0, dec, 0).astype(np.int8)))
            pred = dataclasses.replace(tc, labels=lab, balloon=balloon_counts(lab))
            gt_texts.append(to_tja(tc, title=row["id"]))
            pred_texts.append(to_tja(pred, title=row["id"] + " [slotnet]"))
            gt_n = int((tc.labels > 0).sum())
            stats.append({"key": row["key"], "course": name, "gt_events": gt_n, "pred_events": int((lab > 0).sum())})
        if not gt_texts:
            continue
        (args.out / f"{row['key']}.gt.tja").write_text(join_courses(gt_texts), encoding="utf-8")
        (args.out / f"{row['key']}.pred.tja").write_text(join_courses(pred_texts), encoding="utf-8")
        manifest.append(
            {
                "id": row["key"],
                "title": row["id"],
                "audio": rec["audio_path"].replace("\\", "/"),
                "gt_tja": f"golden/{row['key']}.gt.tja",
                "pred_tja": f"golden/{row['key']}.pred.tja",
                "offset": float(rec["offset"]),
                "bpm": float(rec["bpm"]),
            }
        )
        print(f"{row['id']}: {len(gt_texts)} courses", flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "generate_info.json").write_text(
        json.dumps({"ckpt": str(args.ckpt), "step": ck.get("step"), "split": args.split, "courses": stats}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"{len(manifest)} songs → {args.out}")


if __name__ == "__main__":
    main()
