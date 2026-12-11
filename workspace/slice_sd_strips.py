#!/usr/bin/env python3
"""Slice full-track strip PNGs into fixed-width training windows.

No JSON output. Layout (kohya-style)::

    <out>/
      conditioning/{uuid}.png   # mel crop
      target/{uuid}.png         # chart crop
      target/{uuid}.txt         # prompt with track XX%-YY%
      mask/{uuid}.png           # black=keep (left overlap), white=inpaint

Example::

  python workspace/slice_sd_strips.py \\
    --strips-dir workspace/train/outputs/v09/strip_mock \\
    --out workspace/train/datasets/sd_strip_slices_smoke \\
    --window 1024 --overlap 256
"""

from __future__ import annotations

import argparse
import re
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

_WS = Path(__file__).resolve().parent
_ROOT = _WS.parent

from sd_captions import span_tag, strip_position_tags  # noqa: E402

_UUID_MEL = re.compile(
    r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_sd_mel\.png$",
    re.I,
)


def iter_strip_stems(strips_dir: Path) -> list[str]:
    stems: list[str] = []
    for p in sorted(strips_dir.glob("*_sd_mel.png")):
        m = _UUID_MEL.match(p.name)
        if m:
            stems.append(m.group(1))
    return stems


def window_starts(width: int, window: int, stride: int) -> list[int]:
    if width <= 0:
        return []
    if width <= window:
        return [0]
    starts = list(range(0, width - window + 1, stride))
    last = width - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_mask(h: int, w: int, overlap: int, *, x0: int) -> np.ndarray:
    """Black = keep (left overlap, except first window), white = inpaint."""
    mask = np.full((h, w, 3), 255, dtype=np.uint8)
    keep = min(overlap, w) if x0 > 0 else 0
    if keep > 0:
        mask[:, :keep] = 0
    return mask


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--strips-dir",
        type=Path,
        default=_ROOT / "workspace" / "train" / "outputs" / "v09" / "strip_mock",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=_ROOT / "workspace" / "train" / "datasets" / "sd_strip_slices_smoke",
    )
    ap.add_argument("--window", type=int, default=1024, help="Crop width in px")
    ap.add_argument(
        "--overlap",
        type=int,
        default=256,
        help="Left context width in px (mask keep). Stride = window - overlap.",
    )
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    if args.window < 8:
        raise SystemExit("--window too small")
    if args.overlap < 0 or args.overlap >= args.window:
        raise SystemExit("--overlap must be in [0, window)")
    stride = args.window - args.overlap

    strips_dir = args.strips_dir
    out = args.out
    cond_dir = out / "conditioning"
    tgt_dir = out / "target"
    mask_dir = out / "mask"

    if args.clean and out.exists():
        import shutil

        shutil.rmtree(out)

    cond_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    stems = iter_strip_stems(strips_dir)
    if not stems:
        raise SystemExit(f"no *_sd_mel.png uuid strips in {strips_dir}")

    n_out = 0
    for stem in stems:
        mel_path = strips_dir / f"{stem}_sd_mel.png"
        chart_path = strips_dir / f"{stem}_sd_chart.png"
        cap_path = strips_dir / f"{stem}_sd_caption.txt"
        if not chart_path.is_file():
            print(f"skip {stem}: no chart", flush=True)
            continue
        base_cap = ""
        if cap_path.is_file():
            base_cap = strip_position_tags(cap_path.read_text(encoding="utf-8").strip())
        if not base_cap:
            base_cap = "taiko chart, 4 difficulties"

        mel = np.asarray(Image.open(mel_path).convert("RGB"))
        chart = np.asarray(Image.open(chart_path).convert("RGB"))
        if mel.shape[1] != chart.shape[1]:
            raise SystemExit(f"{stem}: mel/chart width mismatch")
        width = int(mel.shape[1])
        mel_h = int(mel.shape[0])
        chart_h = int(chart.shape[0])

        starts = window_starts(width, args.window, stride)
        for x0 in starts:
            x1 = min(x0 + args.window, width)
            # pad right if track shorter than window
            mw = x1 - x0
            mel_crop = np.zeros((mel_h, args.window, 3), dtype=np.uint8)
            chart_crop = np.zeros((chart_h, args.window, 3), dtype=np.uint8)
            mel_crop[:, :mw] = mel[:, x0:x1]
            chart_crop[:, :mw] = chart[:, x0:x1]

            t0 = x0 / width
            t1 = x1 / width
            cap = f"{base_cap}, {span_tag(t0, t1)}"

            sid = str(uuid.uuid4())
            Image.fromarray(mel_crop).save(cond_dir / f"{sid}.png")
            Image.fromarray(chart_crop).save(tgt_dir / f"{sid}.png")
            (tgt_dir / f"{sid}.txt").write_text(cap + "\n", encoding="utf-8")
            mask = make_mask(chart_h, args.window, args.overlap, x0=x0)
            if mw < args.window:
                # padded tail: keep black (don't inpaint empty pad) — white only real pixels
                mask[:, mw:] = 0
            Image.fromarray(mask).save(mask_dir / f"{sid}.png")
            n_out += 1

        print(
            f"{stem[:8]}… w={width} windows={len(starts)} "
            f"stride={stride} overlap={args.overlap}",
            flush=True,
        )

    readme = out / "README.txt"
    readme.write_text(
        " conditioning/{uuid}.png  mel window\n"
        " target/{uuid}.png        chart window\n"
        " target/{uuid}.txt        prompt (includes track XX%-YY%)\n"
        " mask/{uuid}.png          black=keep left overlap, white=inpaint\n"
        f" window={args.window} overlap={args.overlap} stride={stride}\n"
        f" source={strips_dir}\n",
        encoding="utf-8",
    )
    print(f"done slices={n_out} -> {out}", flush=True)


if __name__ == "__main__":
    main()
