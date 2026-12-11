#!/usr/bin/env python3
"""Generate SD-inpaint preds for golden tracks across LoRA checkpoints.

Writes into golden dir:
  {slug}_sd_pred_{ckpt}.png

Updates manifest.json with sd_preds map per entry.

Example::

  docker compose run --rm sd-inpaint-train \\
    python workspace/sd_inpaint/infer_golden.py \\
      --golden-dir workspace/train/outputs/v09/golden \\
      --lora-root workspace/sd_inpaint/outputs/run1 \\
      --pretrained workspace/sd_inpaint/models/sd15-inpaint
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from tqdm.auto import tqdm

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]


def list_checkpoints(lora_root: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for p in sorted(lora_root.iterdir()):
        if not p.is_dir():
            continue
        if not (p / "adapter_model.safetensors").is_file():
            continue
        name = p.name
        if name.startswith("checkpoint-"):
            key = name.replace("checkpoint-", "")
        else:
            key = name  # lora_final
        found.append((key, p))

    def sort_key(item: tuple[str, Path]) -> tuple[int, str]:
        k = item[0]
        if k.isdigit():
            return (0, f"{int(k):08d}")
        return (1, k)

    found.sort(key=sort_key)
    return found


def load_pipeline(pretrained: Path, device: str):
    from diffusers import StableDiffusionInpaintPipeline

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        str(pretrained),
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_one(
    pipe,
    *,
    mel: Image.Image,
    mask: Image.Image,
    prompt: str,
    steps: int,
    guidance: float,
    seed: int,
) -> Image.Image:
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    out = pipe(
        prompt=prompt,
        negative_prompt="",
        image=mel.convert("RGB"),
        mask_image=mask.convert("L"),
        height=mel.height,
        width=mel.width,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=g,
    ).images[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--golden-dir",
        type=Path,
        default=_ROOT / "workspace" / "train" / "outputs" / "v09" / "golden",
    )
    ap.add_argument(
        "--lora-root",
        type=Path,
        default=_HERE / "outputs" / "run1",
    )
    ap.add_argument(
        "--pretrained",
        type=Path,
        default=_HERE / "models" / "sd15-inpaint",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--checkpoints",
        default="",
        help="Comma list of keys (e.g. 500,1000,lora_final). Empty = all.",
    )
    ap.add_argument("--limit-tracks", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    manifest_path = args.golden_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.limit_tracks:
        manifest = manifest[: args.limit_tracks]

    ckpts = list_checkpoints(args.lora_root)
    if args.checkpoints.strip():
        want = {x.strip() for x in args.checkpoints.split(",") if x.strip()}
        ckpts = [(k, p) for k, p in ckpts if k in want]
    if not ckpts:
        raise SystemExit(f"no checkpoints in {args.lora_root}")

    print(
        f"tracks={len(manifest)} checkpoints={[k for k,_ in ckpts]} device={args.device}",
        flush=True,
    )

    pipe = load_pipeline(args.pretrained, args.device)
    # Keep a clean base UNet to re-wrap per checkpoint
    base_unet = pipe.unet

    for ckpt_key, ckpt_path in ckpts:
        print(f"=== checkpoint {ckpt_key} ({ckpt_path.name}) ===", flush=True)
        # Reset to base then attach adapter
        pipe.unet = base_unet
        pipe.unet = PeftModel.from_pretrained(base_unet, str(ckpt_path))
        pipe.unet.eval()

        for entry in tqdm(manifest, desc=f"pred/{ckpt_key}"):
            sid = entry["id"]
            slug = sid.replace("/", "__").replace("\\", "__")
            mel_rel = entry.get("sd_mel_png")
            mask_rel = entry.get("sd_mask_png")
            cap = entry.get("sd_caption") or ""
            if not mel_rel or not mask_rel:
                print(f"  skip {sid}: missing mel/mask", flush=True)
                continue
            mel_path = args.golden_dir / Path(mel_rel).name
            mask_path = args.golden_dir / Path(mask_rel).name

            out_name = f"{slug}_sd_pred_{ckpt_key}.png"
            out_path = args.golden_dir / out_name
            if args.skip_existing and out_path.is_file():
                preds = entry.setdefault("sd_preds", {})
                preds[ckpt_key] = f"golden/{out_name}"
                continue

            if not mel_path.is_file() or not mask_path.is_file():
                print(f"  missing files for {sid}: {mel_path} / {mask_path}", flush=True)
                continue
            if not cap:
                cap_file = args.golden_dir / f"{slug}_sd_caption.txt"
                if cap_file.is_file():
                    cap = cap_file.read_text(encoding="utf-8").strip()

            mel = Image.open(mel_path)
            mask = Image.open(mask_path)
            try:
                img = generate_one(
                    pipe,
                    mel=mel,
                    mask=mask,
                    prompt=cap or "taiko chart",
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

        # detach adapter for next ckpt (avoid nested Peft wraps)
        if hasattr(pipe.unet, "unload"):
            pipe.unet = pipe.unet.unload()
        pipe.unet = base_unet
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    for entry in manifest:
        preds = entry.get("sd_preds") or {}
        if preds:
            # default to latest numeric or lora_final
            if "lora_final" in preds:
                entry["sd_pred_default"] = "lora_final"
            else:
                nums = sorted([k for k in preds if k.isdigit()], key=int)
                entry["sd_pred_default"] = nums[-1] if nums else next(iter(preds))

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"done -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
