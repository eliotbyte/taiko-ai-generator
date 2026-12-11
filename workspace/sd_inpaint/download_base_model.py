#!/usr/bin/env python3
"""Download SD1.5 inpainting base weights (diffusers layout, safetensors only)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_REPO = "stable-diffusion-v1-5/stable-diffusion-inpainting"
DEFAULT_OUT = Path(__file__).resolve().parent / "models" / "sd15-inpaint"

# Skip giant ckpt / duplicate bins / unused safety checker
ALLOW = [
    "model_index.json",
    "config.json",
    "unet/**",
    "vae/**",
    "text_encoder/**",
    "tokenizer/**",
    "scheduler/**",
    "feature_extractor/**",
]
IGNORE = [
    "*.ckpt",
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.bin",
    "safety_checker/**",
    "README.md",
    ".gitattributes",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--revision", default=None)
    ap.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        help="HF token (or set HF_TOKEN env)",
    )
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"downloading {args.repo} -> {args.out}", flush=True)
    print(f"token={'yes' if args.token else 'no'}", flush=True)
    path = snapshot_download(
        repo_id=args.repo,
        local_dir=str(args.out),
        revision=args.revision,
        token=args.token,
        allow_patterns=ALLOW,
        ignore_patterns=IGNORE,
    )
    print(f"done: {path}", flush=True)
    # quick sanity
    need = ["model_index.json", "unet", "vae", "text_encoder", "tokenizer", "scheduler"]
    for n in need:
        p = args.out / n
        ok = p.exists()
        print(f"  {'OK' if ok else 'MISSING'} {n}", flush=True)


if __name__ == "__main__":
    main()
