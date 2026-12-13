#!/usr/bin/env python3
"""Train SlotNet. Run in Docker (docker compose run --rm train-gpu ...):

    docker compose run --rm train-gpu python workspace/slotnet/train.py --run-name overfit1 --overfit auto --steps 600
    docker compose run --rm train-gpu python workspace/slotnet/train.py --run-name base1 --steps 30000

Checkpoint selection on `val` (subset); final numbers on the 50-song holdout, all courses,
next to the onset / rhythm-prior baselines. Outputs: workspace/train/outputs/slotnet/<run>/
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import MERT_DIR, CACHE_DIR, COURSES, ROOT  # noqa: E402
from slotnet.dataset import GOGO_UNK, REF_NONE, STYLE_DIM, Z_MIN, SongStore, style_table, WindowDataset, collate, items_for, load_index, select  # noqa: E402
from slotnet.evaluate import PriorBaseline, evaluate  # noqa: E402
from slotnet.net import NetConfig, SlotNet, distill_loss, load_init, mask_labels, slotnet_loss  # noqa: E402

OUT_ROOT = ROOT / "workspace" / "train" / "outputs" / "slotnet"


def selection_score(m: dict) -> float:
    a = m["all"]
    return a["f1_k"] + 0.5 * (a["type_acc"] - a["type_major"]) + 0.5 * (a["color_acc"] - a["color_major"])


def fmt(tag: str, res: dict, course: str = "all") -> str:
    m = res["model"][course]
    s = (
        f"{tag} [{course} n={m['n']}] f1@K={m['f1_k']:.3f} (±1t {m['f1_k_tol']:.3f}) f1@.5={m['f1_05']:.3f} dens@.5={m['dens_05']:.2f}"
        f" type={m['type_acc']:.3f} (major {m['type_major']:.3f}) color={m['color_acc']:.3f} (major {m['color_major']:.3f})"
        f" KA pred/gt={m['ka_pred']:.2f}/{m['ka_gt']:.2f}"
    )
    if "f1_dec" in m:
        s += f" || decoded f1={m['f1_dec']:.3f} dens={m['dens_dec']:.2f} color={m['color_dec']:.3f}"
        if "pos_tv" in m:
            s += f" posTV={m['pos_tv']:.3f} densCorr={m['dens_corr']:.3f}"
    for b in ("onset", "prior"):
        if b in res:
            s += f" | {b} f1@K={res[b][course]['f1_k']:.3f}"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--window", type=int, default=768)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--cache", type=Path, default=None, help="cache dir (default: slotnet.data.CACHE_DIR)")
    ap.add_argument("--val-songs", type=int, default=60)
    ap.add_argument("--courses", default=",".join(COURSES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overfit", default="", help="song key, or 'auto': train+eval on one song")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--masked", action="store_true", help="chart-in input + iterative decoding")
    ap.add_argument("--level", action="store_true", help="condition on course LEVEL")
    ap.add_argument("--aug", action="store_true", help="mel gain/tilt/freq-mask augmentation")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--cnn", default="16,32,64", help="CNN channels per block")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mert", action="store_true", help="add cached MERT features (slotnet/mert_cache.py)")
    ap.add_argument("--no-mel", action="store_true", help="drop the mel CNN branch")
    ap.add_argument("--style", action="store_true", help="condition on chart style stats (dataset.STYLE_NAMES)")
    ap.add_argument("--style-drop", type=float, default=0.2, help="share of training windows with style unknown")
    ap.add_argument("--teacher", type=Path, default=None, help="checkpoint to distill from (frozen; may use MERT, the student need not)")
    ap.add_argument("--kd-alpha", type=float, default=0.5, help="weight of the teacher's soft targets vs the GT labels")
    ap.add_argument("--kd-mert", type=float, default=0.0, help=">0: student predicts the teacher's MERT feature from mel (training-only head)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights used for eval/checkpoints (0 = off)")
    ap.add_argument("--ref", action="store_true", help="condition on the next harder course's chart (course cascade)")
    ap.add_argument("--ref-drop", type=float, default=0.3, help="share of training windows with the reference hidden")
    ap.add_argument("--gogo", action="store_true", help="condition on gogo time")
    ap.add_argument("--gogo-drop", type=float, default=0.3, help="share of training windows with gogo unknown")
    ap.add_argument("--init", type=Path, default=None, help="start from this checkpoint's weights (new inputs start at zero)")
    ap.add_argument("--freeze-encoder", action="store_true", help="keep the mel frame encoder fixed (the browser encoder stays the same)")
    ap.add_argument("--vram-fraction", type=float, default=0.9, help="hard cap: OOM instead of silently spilling into shared RAM")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    out_dir = OUT_ROOT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = (out_dir / "train.log").open("a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    courses = tuple(c.strip() for c in args.courses.split(","))
    cache = args.cache or CACHE_DIR
    rows = load_index(cache)
    teacher = None
    if args.teacher:
        tck = torch.load(args.teacher, map_location=device)
        teacher = SlotNet(NetConfig.from_dict(tck["net"])).to(device).eval()
        teacher.load_state_dict(tck["model"])
        for p in teacher.parameters():
            p.requires_grad_(False)
    store = SongStore(cache, MERT_DIR if args.mert or (teacher is not None and teacher.cfg.mert_layers) else None)
    n_mert = len(json.loads((MERT_DIR / "meta.json").read_text())["layers"]) if args.mert else 0
    if args.overfit:
        train_rows = select(rows, "train")
        row = max(train_rows, key=lambda r: r["z"]) if args.overfit == "auto" else next(r for r in rows if r["key"] == args.overfit)
        train_items = val_items = hold_items = items_for([row], courses)
        log(f"overfit on {row['id']} ({len(train_items)} courses)")
    else:
        train_items = items_for(select(rows, "train"), courses)
        val_rows = select(rows, "val")
        random.Random(0).shuffle(val_rows)
        val_items = items_for(val_rows[: args.val_songs], courses)
        hold_items = items_for(select(rows, "holdout"), courses)
    log(f"items: train={len(train_items)} val={len(val_items)} holdout={len(hold_items)}")
    n_excluded = sum(1 for r in rows if r["z"] is None or r["z"] < Z_MIN)
    log(f"songs excluded by alignment gate (z<{Z_MIN}): {n_excluded}/{len(rows)}")

    cfg = NetConfig(
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        dropout=args.dropout,
        cnn_channels=tuple(int(c) for c in args.cnn.split(",")),
        masked=args.masked,
        use_level=args.level,
        mert_layers=n_mert,
        use_mel=not args.no_mel,
        style_dim=STYLE_DIM if args.style else 0,
        mert_distill=args.kd_mert > 0,
        n_courses=len(COURSES),
        ref=args.ref,
        gogo=args.gogo,
    )
    stable = style_table(store, train_items) if args.style else {}
    model = SlotNet(cfg).to(device)
    if args.init:
        ick = torch.load(args.init, map_location=device)
        new = load_init(model, ick["model"])
        log(f"init from {args.init} (step {ick.get('step')}); new weights: {new}")
        if args.style and ick.get("style_table"):
            stable = {**stable, **{k: v for k, v in ick["style_table"].items() if k not in stable}}
    if args.freeze_encoder:
        for p in model.frames.parameters():
            p.requires_grad_(False)
    log(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M" + (f" (teacher {args.teacher}, step {tck['step']})" if teacher else ""))
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema)) if args.ema else None
    eval_model = ema.module if ema else model
    (out_dir / "config.json").write_text(json.dumps({"args": vars(args), "net": cfg.to_dict()}, indent=2, default=str), encoding="utf-8")

    ds = WindowDataset(train_items, store, window=args.window, samples_per_epoch=args.steps * args.batch_size, seed=args.seed, aug=args.aug)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.workers,
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))),
    )
    use_amp = device.type == "cuda" and not args.no_amp
    prior = PriorBaseline(store, train_items)

    best = -1e9
    hist = []
    t0 = time.time()
    keys = ("loss", "presence", "type") + (("kd_presence", "kd_type") if teacher else ()) + (("kd_mert",) if teacher and args.kd_mert > 0 else ())
    run = dict.fromkeys(keys, 0.0) | {"n": 0}
    model.train()
    for step, batch in enumerate(dl, 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        only = None
        if cfg.masked:
            batch["label_in"], only = mask_labels(batch["labels"])
        if cfg.style_dim:
            batch["style_known"] = batch["style_known"] & (torch.rand(batch["style_known"].shape, device=device) >= args.style_drop)
        if cfg.ref:
            hide = torch.rand(batch["ref"].shape[0], 1, device=device) < args.ref_drop
            batch["ref"] = torch.where(hide, torch.full_like(batch["ref"], REF_NONE), batch["ref"])
        if cfg.gogo:
            hide = torch.rand(batch["gogo"].shape[0], 1, device=device) < args.gogo_drop
            batch["gogo"] = torch.where(hide, torch.full_like(batch["gogo"], GOGO_UNK), batch["gogo"])
        if args.freeze_encoder:
            model.frames.eval()  # BatchNorm statistics stay those of the init checkpoint
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(batch)
        losses = slotnet_loss(out, batch["labels"], only=only)
        if teacher is not None:
            # the teacher knows neither the reference chart nor Ura: soft targets only where it
            # sees what the student sees
            n_tc = teacher.cfg.n_courses
            t_ok = (batch["course"] < n_tc) & (batch["ref"] == REF_NONE).all(1) if cfg.ref else batch["course"] < n_tc
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                t_out = teacher({**batch, "course": batch["course"].clamp(max=n_tc - 1), "want_mert": args.kd_mert > 0})
            kd_only = t_ok[:, None].expand_as(batch["labels"])
            kd = distill_loss(out, t_out, batch["labels"], only=kd_only if only is None else only & kd_only)
            losses |= kd
            losses["loss"] = (1 - args.kd_alpha) * losses["loss"] + args.kd_alpha * (kd["kd_presence"] + kd["kd_type"])
            if "kd_mert" in kd:
                losses["loss"] = losses["loss"] + args.kd_mert * kd["kd_mert"]
        if not torch.isfinite(losses["loss"]):
            log(f"step {step}: non-finite loss, skipped")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema:
            ema.update_parameters(model)
        for k in keys:
            run[k] += float(losses[k])
        run["n"] += 1

        if step % 100 == 0:
            n = run["n"]
            kd_s = "".join(f" {k}={run[k] / n:.4f}" for k in keys[3:])
            log(f"step {step} loss={run['loss'] / n:.4f} pres={run['presence'] / n:.4f} type={run['type'] / n:.4f}{kd_s} lr={sched.get_last_lr()[0]:.2e} vram={torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0:.1f}G {time.time() - t0:.0f}s")
            run = dict.fromkeys(keys, 0.0) | {"n": 0}

        if step % args.eval_every == 0 or step == args.steps:
            res = evaluate(eval_model, store, val_items, device, prior, window=args.window)
            score = selection_score(res["model"])
            log(fmt(f"step {step} VAL", res))
            hist.append({"step": step, "val": res, "score": score})
            if score > best:
                best = score
                torch.save({"model": eval_model.state_dict(), "net": cfg.to_dict(), "step": step, "style_table": stable}, out_dir / "best.pt")
                log(f"  best -> {score:.4f}")
        if step >= args.steps:
            break

    torch.save({"model": eval_model.state_dict(), "net": cfg.to_dict(), "step": args.steps, "style_table": stable}, out_dir / "last.pt")
    ck = torch.load(out_dir / "best.pt", map_location=device)
    eval_model.load_state_dict(ck["model"])
    hold = evaluate(eval_model, store, hold_items, device, prior, window=args.window)
    for c in ("all", *courses):
        if c in hold["model"]:
            log(fmt(f"HOLDOUT best@{ck['step']}", hold, c))
    (out_dir / "report.json").write_text(
        json.dumps({"best_step": ck["step"], "holdout": hold, "history": hist}, indent=1), encoding="utf-8"
    )
    log(f"done in {time.time() - t0:.0f}s → {out_dir}")


if __name__ == "__main__":
    main()
