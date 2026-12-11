#!/usr/bin/env python3
"""Windowed SD-inpaint infer for strip golden tracks + stitch preds.

1. Packages player manifest + copies TJAs from square golden (once).
2. For each track × checkpoint: slice mel → inpaint windows → stitch chart.

Example::

  docker compose run --rm sd-inpaint-train \\
    python workspace/sd_inpaint/infer_strip_golden.py \\
      --golden-dir workspace/train/outputs/v09/golden_strip \\
      --source-manifest workspace/train/outputs/v09/golden/manifest.json \\
      --lora-root workspace/sd_inpaint/outputs/strip_run1 \\
      --checkpoints 4000,8000,12000,lora_final
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_WS = _ROOT / "workspace"

sys.path.insert(0, str(_WS))
sys.path.insert(0, str(_HERE))
from sd_captions import span_tag, strip_position_tags  # noqa: E402
from slice_sd_strips import make_mask, window_starts  # noqa: E402


def write_player_manifest(
    *,
    golden_dir: Path,
    source_manifest: Path,
) -> list[dict]:
    """Clone square-golden entries → strip UUID assets + copy TJAs."""
    id_map_path = golden_dir / "id_map.json"
    if not id_map_path.is_file():
        raise SystemExit(f"missing id_map.json in {golden_dir} — render strips first")
    id_map = json.loads(id_map_path.read_text(encoding="utf-8"))
    by_song = id_map.get("by_song_id") or {}
    by_uuid = id_map.get("by_uuid") or {}

    src_entries = json.loads(source_manifest.read_text(encoding="utf-8"))
    src_root = source_manifest.parent
    out: list[dict] = []

    for entry in src_entries:
        sid = entry["id"]
        uid = by_song.get(sid) or entry.get("uuid")
        if not uid or uid not in by_uuid:
            print(f"  skip player package {sid}: no uuid in id_map", flush=True)
            continue
        info = by_uuid[uid]
        e = dict(entry)
        e["uuid"] = uid
        e.pop("sd_mask_png", None)
        # keep existing preds if files still on disk
        old_preds = {
            k: v
            for k, v in (entry.get("sd_preds") or {}).items()
            if (golden_dir / Path(str(v).replace("golden/", "")).name).is_file()
        }
        # also pick up any pred PNGs for this uuid
        for p in golden_dir.glob(f"{uid}_sd_pred_*.png"):
            ckpt = p.name[len(f"{uid}_sd_pred_") : -4]
            old_preds[ckpt] = f"golden/{p.name}"
        if old_preds:
            e["sd_preds"] = old_preds
            if "lora_final" in old_preds:
                e["sd_pred_default"] = "lora_final"
            else:
                nums = sorted([k for k in old_preds if k.isdigit()], key=int)
                e["sd_pred_default"] = nums[-1] if nums else next(iter(old_preds))
        else:
            e.pop("sd_preds", None)
            e.pop("sd_pred_default", None)

        mel_name = info.get("mel") or f"{uid}_sd_mel.png"
        chart_name = info.get("chart") or f"{uid}_sd_chart.png"
        meta_name = info.get("meta") or f"{uid}_sd_meta.json"
        cap_name = info.get("caption") or f"{uid}_sd_caption.txt"

        e["sd_mel_png"] = f"golden/{mel_name}"
        e["sd_chart_png"] = f"golden/{chart_name}"
        e["sd_gt_png"] = e["sd_chart_png"]
        e["sd_meta"] = f"golden/{meta_name}"
        e["sd_caption_txt"] = f"golden/{cap_name}"
        cap_path = golden_dir / cap_name
        if cap_path.is_file():
            e["sd_caption"] = cap_path.read_text(encoding="utf-8").strip()

        slug = sid.replace("/", "__").replace("\\", "__")
        for kind in ("gt_tja", "pred_tja"):
            rel = entry.get(kind) or ""
            src_name = Path(str(rel).replace("golden/", "")).name
            if not src_name:
                src_name = f"{slug}_{'gt' if kind == 'gt_tja' else 'pred'}.tja"
            src = src_root / src_name
            if not src.is_file():
                alt = src_root / f"{slug}_{'gt' if kind == 'gt_tja' else 'pred'}.tja"
                src = alt if alt.is_file() else src
            dst = golden_dir / src_name
            if src.is_file():
                if not dst.is_file() or src.stat().st_mtime > dst.stat().st_mtime:
                    shutil.copy2(src, dst)
                e[kind] = f"golden/{src_name}"
            else:
                print(f"  warn: missing {kind} for {sid}: {src}", flush=True)

        out.append(e)

    man_path = golden_dir / "manifest.json"
    man_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"player manifest={len(out)} -> {man_path}", flush=True)
    return out


def crop_pad(arr: np.ndarray, x0: int, window: int) -> tuple[np.ndarray, int]:
    """Return (H, window, 3) crop; pad right with zeros. Returns (crop, real_width)."""
    h, w, _ = arr.shape
    x1 = min(x0 + window, w)
    mw = x1 - x0
    out = np.zeros((h, window, 3), dtype=np.uint8)
    out[:, :mw] = arr[:, x0:x1]
    return out, mw


def stitch_preds(
    preds: list[np.ndarray],
    starts: list[int],
    *,
    width: int,
    overlap: int,
) -> np.ndarray:
    """Paste window preds; later windows overwrite only non-keep (right of overlap)."""
    if not preds:
        raise ValueError("no preds")
    h = preds[0].shape[0]
    window = preds[0].shape[1]
    canvas = np.zeros((h, width, 3), dtype=np.uint8)
    for i, (x0, crop) in enumerate(zip(starts, preds)):
        x1 = min(x0 + window, width)
        mw = x1 - x0
        if i == 0:
            canvas[:, x0:x1] = crop[:, :mw]
        else:
            keep = min(overlap, mw) if x0 > 0 else 0
            canvas[:, x0 + keep : x1] = crop[:, keep:mw]
    return canvas


def infer_track(
    pipe,
    generate_one,
    *,
    mel: np.ndarray,
    base_cap: str,
    window: int,
    overlap: int,
    steps: int,
    guidance: float,
    seed: int,
) -> Image.Image:
    h, width, _ = mel.shape
    starts = window_starts(width, window, window - overlap)
    crops_out: list[np.ndarray] = []
    for x0 in starts:
        mel_crop, mw = crop_pad(mel, x0, window)
        x1 = min(x0 + window, width)
        t0 = x0 / width
        t1 = x1 / width
        prompt = f"{base_cap}, {span_tag(t0, t1)}"
        mask = make_mask(h, window, overlap, x0=x0)
        if mw < window:
            mask[:, mw:] = 0
        img = generate_one(
            pipe,
            mel=Image.fromarray(mel_crop),
            mask=Image.fromarray(mask),
            prompt=prompt or "taiko chart",
            steps=steps,
            guidance=guidance,
            seed=seed,
        )
        crops_out.append(np.asarray(img.convert("RGB")))
    stitched = stitch_preds(crops_out, starts, width=width, overlap=overlap)
    return Image.fromarray(stitched)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--golden-dir",
        type=Path,
        default=_ROOT / "workspace" / "train" / "outputs" / "v09" / "golden_strip",
    )
    ap.add_argument(
        "--source-manifest",
        type=Path,
        default=_ROOT / "workspace" / "train" / "outputs" / "v09" / "golden" / "manifest.json",
    )
    ap.add_argument(
        "--lora-root",
        type=Path,
        default=_HERE / "outputs" / "strip_run1",
    )
    ap.add_argument(
        "--pretrained",
        type=Path,
        default=_HERE / "models" / "sd15-inpaint",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument(
        "--checkpoints",
        default="4000,8000,12000,lora_final",
        help="Comma list of keys. Empty = all.",
    )
    ap.add_argument("--limit-tracks", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--package-only",
        action="store_true",
        help="Only write player manifest + copy TJAs, then exit.",
    )
    args = ap.parse_args()

    if args.overlap < 0 or args.overlap >= args.window:
        raise SystemExit("--overlap must be in [0, window)")

    manifest = write_player_manifest(
        golden_dir=args.golden_dir,
        source_manifest=args.source_manifest,
    )
    if args.package_only:
        return

    import torch
    from peft import PeftModel
    from tqdm.auto import tqdm

    from infer_golden import generate_one, list_checkpoints, load_pipeline

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    if args.limit_tracks:
        manifest = manifest[: args.limit_tracks]

    ckpts = list_checkpoints(args.lora_root)
    if args.checkpoints.strip():
        want = {x.strip() for x in args.checkpoints.split(",") if x.strip()}
        ckpts = [(k, p) for k, p in ckpts if k in want]
    if not ckpts:
        raise SystemExit(f"no checkpoints in {args.lora_root}")

    print(
        f"tracks={len(manifest)} checkpoints={[k for k, _ in ckpts]} "
        f"window={args.window} overlap={args.overlap} device={args.device}",
        flush=True,
    )

    pipe = load_pipeline(args.pretrained, args.device)
    base_unet = pipe.unet

    for ckpt_key, ckpt_path in ckpts:
        print(f"=== checkpoint {ckpt_key} ({ckpt_path.name}) ===", flush=True)
        pipe.unet = base_unet
        pipe.unet = PeftModel.from_pretrained(base_unet, str(ckpt_path))
        pipe.unet.eval()

        for entry in tqdm(manifest, desc=f"pred/{ckpt_key}"):
            sid = entry["id"]
            uid = entry.get("uuid")
            if not uid:
                print(f"  skip {sid}: no uuid", flush=True)
                continue
            mel_rel = entry.get("sd_mel_png")
            if not mel_rel:
                print(f"  skip {sid}: no mel", flush=True)
                continue
            mel_path = args.golden_dir / Path(mel_rel).name
            out_name = f"{uid}_sd_pred_{ckpt_key}.png"
            out_path = args.golden_dir / out_name
            if args.skip_existing and out_path.is_file():
                preds = entry.setdefault("sd_preds", {})
                preds[ckpt_key] = f"golden/{out_name}"
                continue
            if not mel_path.is_file():
                print(f"  missing mel {mel_path}", flush=True)
                continue

            cap = entry.get("sd_caption") or ""
            cap_file = args.golden_dir / f"{uid}_sd_caption.txt"
            if not cap and cap_file.is_file():
                cap = cap_file.read_text(encoding="utf-8").strip()
            base_cap = strip_position_tags(cap) if cap else "taiko chart, 4 difficulties"

            mel = np.asarray(Image.open(mel_path).convert("RGB"))
            try:
                img = infer_track(
                    pipe,
                    generate_one,
                    mel=mel,
                    base_cap=base_cap,
                    window=args.window,
                    overlap=args.overlap,
                    steps=args.steps,
                    guidance=args.guidance,
                    seed=args.seed,
                )
            except Exception as e:  # noqa: BLE001
                print(f"  FAIL {sid} / {ckpt_key}: {e}", flush=True)
                continue
            img.save(out_path)
            preds = entry.setdefault("sd_preds", {})
            preds[ckpt_key] = f"golden/{out_name}"
            if "lora_final" in preds:
                entry["sd_pred_default"] = "lora_final"
            else:
                nums = sorted([k for k in preds if k.isdigit()], key=int)
                entry["sd_pred_default"] = nums[-1] if nums else ckpt_key
            # flush so player can pick up mid-run
            man_path = args.golden_dir / "manifest.json"
            man_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        if hasattr(pipe.unet, "unload"):
            pipe.unet = pipe.unet.unload()
        pipe.unet = base_unet
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    for entry in manifest:
        preds = entry.get("sd_preds") or {}
        if not preds:
            continue
        if "lora_final" in preds:
            entry["sd_pred_default"] = "lora_final"
        else:
            nums = sorted([k for k in preds if k.isdigit()], key=int)
            entry["sd_pred_default"] = nums[-1] if nums else next(iter(preds))

    man_path = args.golden_dir / "manifest.json"
    man_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"done -> {man_path}", flush=True)


if __name__ == "__main__":
    main()
