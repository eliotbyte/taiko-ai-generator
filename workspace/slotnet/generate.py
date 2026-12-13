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
from slotnet.dataset import STYLE_NAMES, SongStore, chart_style, course_ok, items_for, load_index, select  # noqa: E402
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


def drop_adjacent(labels: np.ndarray, p_ev: np.ndarray, min_gap: int = 2) -> np.ndarray:
    """Of two hits closer than min_gap ticks (1/12 beat apart: 48th notes, absent from human charts
    below Oni and rare there), keep the one the model was surer of."""
    out = labels.copy()
    last = -10**9
    for i in np.flatnonzero((out >= 1) & (out <= 4)):
        if i - last < min_gap:
            if p_ev[i] > p_ev[last]:
                out[last] = 0
                last = i
            else:
                out[i] = 0
        else:
            last = i
    return out


def _flip(out: np.ndarray, idx: np.ndarray, score: np.ndarray, want: int, mapping: dict[int, int]) -> None:
    """Apply mapping to the `want` entries of idx with the highest score."""
    if want <= 0 or not len(idx):
        return
    for i in idx[np.argsort(-score, kind="stable")[:want]]:
        out[i] = mapping[int(out[i])]


def rebalance(labels: np.ndarray, p_ty: np.ndarray, ka_share: float | None, big_share: float | None,
              balloon_share: float | None = 0.35) -> np.ndarray:
    """Argmax decoding drifts to the majority class (small DON, roll). Move the hits/spans whose
    type the model found closest to the other side until the shares match the targets: KA share and
    big-note share among hits (course+level medians from training), balloons among roll/balloon
    spans (35% in training charts, every course). p_ty: type-head probabilities [N, 9] (class-1)."""
    out = labels.copy()
    lp = np.log(np.clip(p_ty, 1e-9, 1))
    def fam(cls: tuple[int, ...]) -> np.ndarray:
        return np.logaddexp.reduce(lp[:, [c - 1 for c in cls]], axis=1)
    hits = np.flatnonzero((out >= 1) & (out <= 4))
    n = len(hits)
    if n and ka_share is not None:
        ka = np.isin(out[hits], (2, 4))
        margin = (fam((2, 4)) - fam((1, 3)))[hits]
        diff = int(round(ka_share * n)) - int(ka.sum())
        if diff > 0:
            _flip(out, hits[~ka], margin[~ka], diff, {1: 2, 3: 4})
        else:
            _flip(out, hits[ka], -margin[ka], -diff, {2: 1, 4: 3})
    if n and big_share is not None:
        big = np.isin(out[hits], (3, 4))
        margin = (fam((3, 4)) - fam((1, 2)))[hits]
        diff = int(round(big_share * n)) - int(big.sum())
        if diff > 0:
            _flip(out, hits[~big], margin[~big], diff, {1: 3, 2: 4})
        else:
            _flip(out, hits[big], -margin[big], -diff, {3: 1, 4: 2})
    heads = np.flatnonzero(np.isin(out, (5, 6, 7, 8)))
    if len(heads) and balloon_share is not None:
        bal = np.isin(out[heads], (7, 8))
        diff = int(round(balloon_share * len(heads))) - int(bal.sum())
        if diff > 0:
            margin = (fam((7, 8)) - fam((5, 6)))[heads]
            _flip(out, heads[~bal], margin[~bal], diff, {5: 7, 6: 8})
    return out


def measure_ids(beat: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Measure index per tick from the cached beat-in-measure / position-in-beat arrays."""
    start = (np.asarray(beat) == 0) & (np.asarray(pos) == 0)
    return np.cumsum(start) - 1


def repeat_rate(labels: np.ndarray, meas: np.ndarray, lags: tuple[int, ...] = (1, 2, 4)) -> float:
    """Share of non-empty measures identical to the measure 1, 2 or 4 back (humans repeat a
    2- or 4-bar phrase about twice as often as the bar right before)."""
    ids = np.unique(meas[meas >= 0])
    bars = {m: labels[meas == m].tobytes() for m in ids}
    full = [m for m in ids if any(bars[m])]
    if len(full) < 2:
        return 0.0
    return sum(any(bars.get(m - g) == bars[m] for g in lags) for m in full) / len(full)


def target_table(store: SongStore) -> dict[str, dict[str, float]]:
    """Means over training charts per course and course:level (>= 20 charts): big-note share,
    roll/balloon heads per 4 bars, measure repeat rate. Means, not the style-table medians: many
    charts have few big notes or rolls, so the median sits well below what one hears on average."""
    jb, js = STYLE_NAMES.index("big_share"), STYLE_NAMES.index("sustain_rate")
    by: dict[str, list[tuple[float, float, float]]] = {}
    for it in items_for(select(load_index(CACHE_DIR), "train")):
        lab, pos = store.arr(it, "labels"), store.arr(it, "pos")
        v = chart_style(lab, pos)
        r = repeat_rate(np.maximum(lab, 0), measure_ids(store.arr(it, "beat"), pos))
        for k in (it.name, f"{it.name}:{it.level}"):
            by.setdefault(k, []).append((float(v[jb]), float(v[js]), r))
    return {k: dict(zip(("big", "sustain", "repeat"), np.mean(v, 0).tolist()))
            for k, v in by.items() if len(v) >= 20 or ":" not in k}


def add_sustains(labels: np.ndarray, p_ty: np.ndarray, rate: float, ticks_per_beat: int = 12,
                 min_free_beats: float = 2.0) -> np.ndarray:
    """Turn hits into rolls until there are `rate` roll/balloon heads per 4 bars (16 beats). Only a
    hit followed by >= min_free_beats without notes qualifies (the roll fills that gap and ends half a
    beat before the next note, like make_playable); the hits where the model's roll+balloon
    probability is highest go first."""
    out = labels.copy()
    tpb = ticks_per_beat
    beats = max(1.0, len(out) / tpb)
    want = int(round(rate * beats / 16)) - int(np.isin(out, (5, 6, 7, 8)).sum())
    if want <= 0:
        return out
    ev = np.flatnonzero(out > 0)
    nxt = np.append(ev[1:], len(out) + tpb)  # next event (END counts) after each event
    ok = np.isin(out[ev], (1, 2, 3, 4)) & (nxt - ev >= min_free_beats * tpb) & (nxt < len(out))
    cand, ends = ev[ok], nxt[ok] - tpb // 2
    score = np.log(np.clip(p_ty[cand][:, 4:8].sum(1), 1e-9, 1))
    for k in np.argsort(-score, kind="stable")[:want]:
        i = cand[k]
        out[i] = C["ROLL_BIG"] if out[i] in (3, 4) else C["ROLL"]
        out[ends[k]] = C["END"]
    return out


def repeat_motifs(labels: np.ndarray, meas: np.ndarray, feat: np.ndarray, target: float,
                  min_sim: dict[int, float] | None = None, min_overlap: float = 0.5) -> np.ndarray:
    """Human charts repeat a measure when the music repeats; the model re-decides every measure and
    rarely lands on the same pattern twice. For measures whose audio (per-tick features, `feat`
    [N, D]) is close to a measure 1, 2 or 4 back (cosine >= min_sim[lag]; in training charts the
    pattern is then repeated in ~30-50% of cases) and whose note onsets mostly
    agree (Jaccard >= min_overlap), copy the earlier measure's notes, most similar pairs first,
    until the repeat rate reaches `target`. Measures with rolls/balloons are left alone."""
    min_sim = min_sim or {1: 0.7, 2: 0.6, 4: 0.6}
    out = labels.copy()
    ids = np.unique(meas[meas >= 0])
    span = {m: np.flatnonzero(meas == m) for m in ids}
    f = feat - feat.mean(0)
    f /= f.std(0) + 1e-6
    cands = []
    for m in ids:
        a = span[m]
        if np.isin(out[a], (5, 6, 7, 8, 9)).any() or not (out[a] > 0).any():
            continue
        for lag in min_sim:
            b = span.get(m - lag)
            if b is None or len(b) != len(a) or np.isin(out[b], (5, 6, 7, 8, 9)).any() or not (out[b] > 0).any():
                continue
            va, vb = f[a].ravel(), f[b].ravel()
            sim = float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))
            oa, ob = out[a] > 0, out[b] > 0
            jac = (oa & ob).sum() / max(1, (oa | ob).sum())
            if sim >= min_sim[lag] and jac >= min_overlap and not np.array_equal(out[a], out[b]):
                cands.append((sim, m, lag))
    for sim, m, lag in sorted(cands, reverse=True):
        if repeat_rate(out, meas) >= target:
            break
        a, b = span[m], span[m - lag]
        if not np.isin(out[a], (5, 6, 7, 8, 9)).any() and not np.isin(out[b], (5, 6, 7, 8, 9)).any():
            out[a] = out[b]
    return out


# hits per second of balloon, median of the dataset's charts per course (player/src/gen/post.ts too)
BALLOON_RATE = {"Easy": 4.8, "Normal": 6.0, "Hard": 8.5, "Oni": 10.7, "Edit": 12.9}


def balloon_counts(labels: np.ndarray, course: str = "Oni", bpm: float = 120.0, ticks_per_beat: int = 12) -> list[int]:
    """Hits per balloon: the course's median hits per second of balloon, at least 2 (a flat 4 per
    beat asked 2-2.5x too much on Easy and Normal)."""
    rate = BALLOON_RATE.get(course, BALLOON_RATE["Oni"])
    counts = []
    open_at = -1
    for i, c in enumerate(labels):
        if c in _BALLOONS:
            open_at = i
        elif c == C["END"] and open_at >= 0 and labels[open_at] in _BALLOONS:
            sec = (i - open_at) / ticks_per_beat * 60.0 / bpm
            counts.append(max(2, int(round(rate * sec))))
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
    ap.add_argument("--ka-calibrate", action="store_true", help="shift KA vs DON so the KA share matches the model's expected share (more KA, less colour accuracy)")
    ap.add_argument("--raw", action="store_true", help="no drop_adjacent/rebalance (model argmax as is)")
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
    targets = {} if args.raw else target_table(store)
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
            it = items[name]
            dec, p_ev, p_ty = decode_song(model, store, it, device, calib=args.calib, ka_calibrate=args.ka_calibrate)
            lab = np.where(dec > 0, dec, 0).astype(np.int8)
            if not args.raw:
                lab = drop_adjacent(lab, p_ev)
            lab = consolidate_sustains(make_playable(lab))
            if not args.raw:
                sv = store.style_table.get(f"{it.name}:{it.level}") or store.style_table.get(it.name)
                ka_t = sv[STYLE_NAMES.index("ka_share")] if sv else None
                tg = targets.get(f"{it.name}:{it.level}", targets.get(it.name))
                lab = add_sustains(lab, p_ty, tg["sustain"])
                lab = rebalance(lab, p_ty, ka_t, tg["big"])
                meas = measure_ids(store.arr(it, "beat"), store.arr(it, "pos"))
                feat = np.asarray(store.mel(it.key), dtype=np.float32)[store.arr(it, "frames")]
                lab = repeat_motifs(lab, meas, feat, tg["repeat"])
            pred = dataclasses.replace(tc, labels=lab, balloon=balloon_counts(lab, it.name, float(np.median(tc.bpm))))
            gt_texts.append(to_tja(tc, title=row["id"]))
            pred_texts.append(to_tja(pred, title=row["id"] + " [slotnet]"))
            gt_n = int((tc.labels > 0).sum())
            g, q = (tc.labels > 0) & (tc.labels < 9), (lab > 0) & (lab < 9)
            stats.append({"key": row["key"], "course": name, "gt_events": gt_n, "pred_events": int((lab > 0).sum()),
                          "exact_tp": int((g & q & (tc.labels == lab)).sum()), "onset_tp": int((g & q).sum()),
                          "gt_notes": int(g.sum()), "pred_notes": int(q.sum())})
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
