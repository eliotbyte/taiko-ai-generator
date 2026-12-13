#!/usr/bin/env python3
"""Song-level chart metadata from audio: gogo time, demo start, genre, star level per course and
whether the song gets an Ura (Edit) course.

Input is one token per beat: the frozen SlotNet frame encoder's features pooled over the beat
(mean and max) plus the mean log-mel of the beat, beat-in-bar and BPM. A small Transformer over
the beats feeds per-beat heads (gogo, demo start) and pooled song heads (genre, levels, Ura).
The same pooling runs in the browser on the detected beat grid (player/src/gen/meta.ts).

    # 1) beat features from the encoder of a checkpoint (GPU, a few minutes)
    docker compose run --rm train-gpu python workspace/slotnet/meta.py extract --ckpt workspace/train/outputs/slotnet/cascade-v1/best.pt
    # 2) train + holdout report
    docker compose run --rm train-gpu python workspace/slotnet/meta.py train --run-name meta-v1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import CACHE_DIR, COURSES, FPS, MAX_BEAT, MAX_LEVEL, ROOT, load_records, song_key  # noqa: E402
from slotnet.dataset import Z_MIN, load_index  # noqa: E402
from slotnet.net import NetConfig, SlotNet  # noqa: E402
from train.grid import offset_pad  # noqa: E402

FEAT_DIR = ROOT / "workspace" / "cache" / "meta"
OUT_ROOT = ROOT / "workspace" / "train" / "outputs" / "meta"
GENRES = ("Pop", "Anime", "Vocaloid", "Children and Folk", "Variety", "Classical", "Game Music", "Namco Original")
LEVEL_COURSES = COURSES  # Easy, Normal, Hard, Oni, Edit
MAX_BEATS = 1024


def pack_genre(song_id: str) -> int:
    pack = song_id.split("/")[0]
    name = pack.split(" ", 1)[1] if pack[:2].isdigit() else pack
    return GENRES.index(name) if name in GENRES else -1


def beat_pool(feats: np.ndarray, mel: np.ndarray, beat_frames: np.ndarray) -> np.ndarray:
    """[T, D] features, [T, 80] mel, frame of each beat → [B, 2D + 80] (mean, max of feats; mean mel)
    over [beat, next beat). The last beat spans one median beat length."""
    t = len(feats)
    bf = np.asarray(beat_frames, dtype=np.int64)
    step = int(np.median(np.diff(bf))) if len(bf) > 1 else 50
    ends = np.append(bf[1:], bf[-1] + step)
    out = np.zeros((len(bf), feats.shape[1] * 2 + mel.shape[1]), dtype=np.float32)
    for i, (a, b) in enumerate(zip(bf, ends)):
        a, b = min(max(a, 0), t - 1), min(max(b, a + 1), t)
        seg = feats[a:b]
        out[i, : feats.shape[1]] = seg.mean(0)
        out[i, feats.shape[1] : 2 * feats.shape[1]] = seg.max(0)
        out[i, 2 * feats.shape[1] :] = mel[a:b].mean(0)
    return out


# ---------------------------------------------------------------- extraction


@torch.no_grad()
def encode(frames: nn.Module, mel: np.ndarray, device: torch.device, chunk: int = 3000, ctx: int = 24) -> np.ndarray:
    """Frame encoder over a whole song in chunks (receptive field ±21 frames < ctx: exact)."""
    out = []
    for s in range(0, len(mel), chunk):
        a, b = max(0, s - ctx), min(len(mel), s + chunk + ctx)
        x = torch.from_numpy(np.asarray(mel[a:b], dtype=np.float32)).unsqueeze(0).to(device)
        f = frames(x)[0].float().cpu().numpy()
        out.append(f[s - a : s - a + min(chunk, len(mel) - s)])
    return np.concatenate(out)


def extract(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=device)
    model = SlotNet(NetConfig.from_dict(ck["net"])).to(device).eval()
    model.load_state_dict(ck["model"])
    recs = {song_key(r): r for r in load_records()}
    rows = load_index(CACHE_DIR)
    if args.limit:
        rows = rows[: args.limit]
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = []
    for i, row in enumerate(rows, 1):
        key = row["key"]
        rec = recs.get(key)
        if rec is None:
            continue
        with np.load(CACHE_DIR / key / "grid.npz") as z:
            g = {k: z[k] for k in z.files if k.startswith("Oni_")}
        mel = np.load(CACHE_DIR / key / "mel.npy")
        feats = encode(model.frames, mel, device)
        on_beat = np.flatnonzero(g["Oni_pos"] == 0)
        bfr = g["Oni_frames"][on_beat]
        x = beat_pool(feats, np.asarray(mel, dtype=np.float32), bfr)
        pad = offset_pad(float(rec["offset"]))
        demo = rec.get("demostart")
        demo_beat = int(np.argmin(np.abs(bfr - (float(demo) + pad) * FPS))) if demo else -1
        np.savez(
            FEAT_DIR / f"{key}.npz",
            x=x.astype(np.float16),
            beat=np.minimum(g["Oni_beat"][on_beat], MAX_BEAT - 1).astype(np.int8),
            bpm=g["Oni_bpm"][on_beat].astype(np.float32),
            gogo=g["Oni_gogo"][on_beat].astype(np.int8),
            valid=(g["Oni_labels"][on_beat] >= 0).astype(np.int8),
        )
        levels = [int(row["courses"][c]["level"] or 0) if c in row["courses"] else 0 for c in LEVEL_COURSES]
        meta.append({"key": key, "genre": pack_genre(row["id"]), "levels": levels, "demo_beat": demo_beat,
                     "split": row["split"], "holdout": row["holdout"], "z": row["z"], "n_beats": int(len(bfr))})
        if i % 200 == 0:
            print(f"  {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    (FEAT_DIR / "index.json").write_text(json.dumps({"ckpt": str(args.ckpt), "rows": meta}, indent=0), encoding="utf-8")
    print(f"done {len(meta)} songs in {time.time() - t0:.0f}s → {FEAT_DIR}")


# ---------------------------------------------------------------- model


class MetaNet(nn.Module):
    def __init__(self, d_in: int, d: int = 256, layers: int = 4, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout), nn.Linear(d_in, d))
        self.beat_emb = nn.Embedding(MAX_BEAT, d)
        self.bpm_proj = nn.Linear(1, d)
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.gogo = nn.Linear(d, 1)
        self.demo = nn.Linear(d, 1)
        self.pool = nn.Linear(d, 1)  # attention pooling for the song heads
        self.genre = nn.Linear(d, len(GENRES))
        self.level = nn.Linear(d, len(LEVEL_COURSES) * MAX_LEVEL)  # classes 1..MAX_LEVEL
        self.ura = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor, beat: torch.Tensor, log_bpm: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """x [B, N, d_in], beat [B, N], log_bpm [B, N], mask [B, N] True = real beat."""
        from slotnet.net import _sinusoid

        h = self.inp(x) + self.beat_emb(beat) + self.bpm_proj(log_bpm.unsqueeze(-1)) + _sinusoid(x.shape[1], self.norm.normalized_shape[0], x.device)
        h = self.norm(self.enc(h, src_key_padding_mask=~mask))
        w = self.pool(h).squeeze(-1).masked_fill(~mask, -1e4)
        s = (torch.softmax(w, 1).unsqueeze(-1) * h).sum(1)
        return {
            "gogo": self.gogo(h).squeeze(-1),
            "demo": self.demo(h).squeeze(-1).masked_fill(~mask, -1e4),
            "genre": self.genre(s),
            "level": self.level(s).view(-1, len(LEVEL_COURSES), MAX_LEVEL),
            "ura": self.ura(s).squeeze(-1),
        }


class SongSet(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], crop: bool, n: int = 0) -> None:
        self.rows, self.crop, self.n = rows, crop, n or len(rows)
        self.cache: dict[str, dict] = {}

    def __len__(self) -> int:
        return self.n

    def load(self, key: str) -> dict:
        if key not in self.cache:
            with np.load(FEAT_DIR / f"{key}.npz") as z:
                self.cache[key] = {k: z[k] for k in z.files}
        return self.cache[key]

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i % len(self.rows)] if not self.crop else random.choice(self.rows)
        d = self.load(row["key"])
        n = len(d["x"])
        a, b = 0, n
        if self.crop and n > 64 and random.random() < 0.7:  # the browser sees a cut of the song
            m = random.randint(max(64, int(n * 0.55)), n)
            a = random.randint(0, n - m)
            b = a + m
        b = min(b, a + MAX_BEATS)
        demo = row["demo_beat"] - a if a <= row["demo_beat"] < b else -1
        return {
            "x": torch.from_numpy(d["x"][a:b].astype(np.float32)),
            "beat": torch.from_numpy(d["beat"][a:b].astype(np.int64)),
            "log_bpm": torch.from_numpy(np.log(np.clip(d["bpm"][a:b], 1, None) / 120.0)),
            "gogo": torch.from_numpy(np.where(d["valid"][a:b] > 0, d["gogo"][a:b], -1).astype(np.int64)),
            "demo": torch.tensor(demo),
            "genre": torch.tensor(row["genre"]),
            "levels": torch.tensor(row["levels"]),
        }


def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    n = max(len(b["x"]) for b in batch)
    out = {
        "x": torch.zeros(len(batch), n, batch[0]["x"].shape[1]),
        "beat": torch.zeros(len(batch), n, dtype=torch.long),
        "log_bpm": torch.zeros(len(batch), n),
        "gogo": torch.full((len(batch), n), -1, dtype=torch.long),
        "mask": torch.zeros(len(batch), n, dtype=torch.bool),
    }
    for i, b in enumerate(batch):
        m = len(b["x"])
        for k in ("x", "beat", "log_bpm", "gogo"):
            out[k][i, :m] = b[k]
        out["mask"][i, :m] = True
    for k in ("demo", "genre", "levels"):
        out[k] = torch.stack([b[k] for b in batch])
    return out


def losses(out: dict, b: dict) -> dict[str, torch.Tensor]:
    g = b["gogo"] >= 0
    res = {"gogo": F.binary_cross_entropy_with_logits(out["gogo"][g], b["gogo"][g].float())}
    d = b["demo"] >= 0
    if d.any():  # soft target ±2 beats around the demo start
        n = out["demo"].shape[1]
        idx = torch.arange(n, device=d.device)[None]
        tgt = torch.exp(-0.5 * ((idx - b["demo"][:, None]) / 2.0) ** 2) * b["mask"]
        tgt = tgt / tgt.sum(1, keepdim=True).clamp(min=1e-6)
        res["demo"] = -(tgt[d] * F.log_softmax(out["demo"][d].float(), -1)).sum(1).mean()
    else:
        res["demo"] = out["demo"].sum() * 0
    gm = b["genre"] >= 0
    res["genre"] = F.cross_entropy(out["genre"][gm], b["genre"][gm]) if gm.any() else out["genre"].sum() * 0
    lv = b["levels"]
    lm = lv > 0
    res["level"] = F.cross_entropy(out["level"][lm], (lv[lm] - 1).clamp(max=MAX_LEVEL - 1))
    res["ura"] = F.binary_cross_entropy_with_logits(out["ura"], (lv[:, LEVEL_COURSES.index("Edit")] > 0).float())
    res["loss"] = res["gogo"] + 0.5 * res["demo"] + 0.5 * res["genre"] + res["level"] + 0.5 * res["ura"]
    return res


@torch.no_grad()
def evaluate(model: MetaNet, rows: list[dict], device: torch.device, prior_levels: np.ndarray) -> dict:
    model.eval()
    ds = SongSet(rows, crop=False)
    gogo_tp = gogo_p = gogo_t = 0
    demo_hit = demo_n = 0
    genre_ok = 0
    lev_err = {c: [] for c in LEVEL_COURSES}
    lev_base = {c: [] for c in LEVEL_COURSES}
    ura_scores, ura_true = [], []
    for i in range(len(rows)):
        b = collate([ds[i]])
        b = {k: v.to(device) for k, v in b.items()}
        out = model(b["x"], b["beat"], b["log_bpm"], b["mask"])
        g = b["gogo"][0] >= 0
        pg = torch.sigmoid(out["gogo"][0][g]) > 0.5
        tg = b["gogo"][0][g] > 0
        gogo_tp += int((pg & tg).sum()); gogo_p += int(pg.sum()); gogo_t += int(tg.sum())
        if b["demo"][0] >= 0:
            demo_n += 1
            demo_hit += int(abs(int(out["demo"][0].argmax()) - int(b["demo"][0])) <= 8)  # within 2 bars
        genre_ok += int(int(out["genre"][0].argmax()) == int(b["genre"][0]))
        exp = (torch.softmax(out["level"][0].float(), -1) * torch.arange(1, MAX_LEVEL + 1, device=device)).sum(-1)
        for ci, c in enumerate(LEVEL_COURSES):
            t = int(b["levels"][0, ci])
            if t > 0:
                lev_err[c].append(abs(float(exp[ci]) - t))
                lev_base[c].append(abs(prior_levels[ci] - t))
        ura_scores.append(float(torch.sigmoid(out["ura"][0]))); ura_true.append(int(b["levels"][0, -1] > 0))
    model.train()
    prec, rec = gogo_tp / max(gogo_p, 1), gogo_tp / max(gogo_t, 1)
    us, ut = np.array(ura_scores), np.array(ura_true)
    auc = float(((us[ut == 1][:, None] > us[ut == 0][None]).mean())) if ut.any() and (1 - ut).any() else float("nan")
    return {
        "n": len(rows),
        "gogo_f1": 2 * prec * rec / max(prec + rec, 1e-9), "gogo_prec": prec, "gogo_rec": rec,
        "demo_2bars": demo_hit / max(demo_n, 1),
        "genre_acc": genre_ok / len(rows),
        "level_mae": {c: float(np.mean(v)) for c, v in lev_err.items() if v},
        "level_mae_median_baseline": {c: float(np.mean(v)) for c, v in lev_base.items() if v},
        "level_within1": {c: float(np.mean(np.array(v) <= 1.0)) for c, v in lev_err.items() if v},
        "ura_auc": auc, "ura_rate": float(ut.mean()),
    }


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    rows = [r for r in json.loads((FEAT_DIR / "index.json").read_text(encoding="utf-8"))["rows"] if r["z"] is not None and r["z"] >= Z_MIN]
    tr = [r for r in rows if not r["holdout"] and r["split"] == "train"]
    va = [r for r in rows if not r["holdout"] and r["split"] == "val"]
    ho = [r for r in rows if r["holdout"]]
    out_dir = OUT_ROOT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = (out_dir / "train.log").open("a", encoding="utf-8")

    def log(m: str) -> None:
        print(m, flush=True); log_f.write(m + "\n"); log_f.flush()

    log(f"songs train={len(tr)} val={len(va)} holdout={len(ho)}")
    lv = np.array([r["levels"] for r in tr], dtype=float)
    prior = np.array([np.median(lv[lv[:, i] > 0, i]) if (lv[:, i] > 0).any() else 0 for i in range(lv.shape[1])])
    d_in = SongSet(tr, crop=False)[0]["x"].shape[1]
    model = MetaNet(d_in, args.d_model, args.layers).to(device)
    log(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, d_in={d_in}")
    dl = torch.utils.data.DataLoader(SongSet(tr, crop=True, n=args.steps * args.batch_size), batch_size=args.batch_size, collate_fn=collate, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    best, t0 = -1e9, time.time()
    run: dict[str, float] = {}
    for step, b in enumerate(dl, 1):
        b = {k: v.to(device) for k, v in b.items()}
        res = losses(model(b["x"], b["beat"], b["log_bpm"], b["mask"]), b)
        opt.zero_grad(set_to_none=True)
        res["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        for k, v in res.items():
            run[k] = run.get(k, 0.0) + float(v)
        if step % 200 == 0:
            log(f"step {step} " + " ".join(f"{k}={v / 200:.3f}" for k, v in run.items()) + f" {time.time() - t0:.0f}s")
            run = {}
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(model, va, device, prior)
            score = m["gogo_f1"] + m["demo_2bars"] * 0.5 + m["genre_acc"] * 0.5 - float(np.mean(list(m["level_mae"].values()))) + 0.5 * m["ura_auc"]
            log(f"step {step} VAL {json.dumps(m)}")
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "d_in": d_in, "d_model": args.d_model, "layers": args.layers, "step": step,
                            "prior_levels": prior.tolist(), "genres": GENRES, "courses": LEVEL_COURSES}, out_dir / "best.pt")
                log(f"  best -> {score:.4f}")
        if step >= args.steps:
            break
    ck = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    m = evaluate(model, ho, device, prior)
    log(f"HOLDOUT best@{ck['step']} {json.dumps(m, indent=1)}")
    (out_dir / "report.json").write_text(json.dumps({"best_step": ck["step"], "holdout": m}, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--ckpt", type=Path, required=True)
    e.add_argument("--limit", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--run-name", required=True)
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--d-model", type=int, default=256)
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--eval-every", type=int, default=500)
    t.add_argument("--seed", type=int, default=0)
    for p in (e, t):
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    (extract if args.cmd == "extract" else train)(args)


if __name__ == "__main__":
    main()
