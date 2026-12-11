#!/usr/bin/env python3
"""Build full SD strip training data: long strips → window slices.

Step 1 — full-track mel/chart strips (UUID names).
Step 2 — fixed-width windows with track XX%-YY% captions + overlap masks.

No JSON in the slices out dir. Optional plain ``strips/index.txt`` for resume.

Example::

  python workspace/build_sd_strip_dataset.py --resume
  python workspace/build_sd_strip_dataset.py --limit 20 --clean
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from render_sd_chart_images import COURSES, render_one, save_png  # noqa: E402
from sd_captions import (  # noqa: E402
    DEFAULT_CHART_STYLE,
    DEFAULT_GENRE_CHUNKS,
    caption_for_song,
    load_jsonl_index,
    span_tag,
    strip_position_tags,
)
from slice_sd_strips import make_mask, window_starts  # noqa: E402

PRESET = {
    "cell_w": 8,
    "cell_h": 32,
    "mel_h": 128,
    "layout": "strip_split",
}


def load_golden_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    return {e["id"] for e in data if e.get("id")}


def iter_unified(unified: Path, *, split: str) -> list[dict]:
    import json

    rows: list[dict] = []
    with unified.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("split") == split:
                rows.append(rec)
    return rows


def load_index(path: Path) -> dict[str, str]:
    """song_id → uuid from plain index.txt."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            out[parts[1]] = parts[0]
    return out


def append_index(path: Path, sample_uuid: str, song_id: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{sample_uuid}\t{song_id}\n")


def slice_one_strip(
    *,
    mel: np.ndarray,
    chart: np.ndarray,
    base_cap: str,
    song_id: str,
    out_cond: Path,
    out_tgt: Path,
    out_mask: Path,
    slices_index: Path,
    window: int,
    overlap: int,
) -> int:
    width = int(mel.shape[1])
    mel_h = int(mel.shape[0])
    chart_h = int(chart.shape[0])
    stride = window - overlap
    n = 0
    for order, x0 in enumerate(window_starts(width, window, stride)):
        x1 = min(x0 + window, width)
        mw = x1 - x0
        mel_crop = np.zeros((mel_h, window, 3), dtype=np.uint8)
        chart_crop = np.zeros((chart_h, window, 3), dtype=np.uint8)
        mel_crop[:, :mw] = mel[:, x0:x1]
        chart_crop[:, :mw] = chart[:, x0:x1]
        t0 = x0 / max(width, 1)
        t1 = x1 / max(width, 1)
        cap = f"{base_cap}, {span_tag(t0, t1)}"
        sid = str(uuid.uuid4())
        Image.fromarray(mel_crop).save(out_cond / f"{sid}.png")
        Image.fromarray(chart_crop).save(out_tgt / f"{sid}.png")
        (out_tgt / f"{sid}.txt").write_text(cap + "\n", encoding="utf-8")
        mask = make_mask(chart_h, window, overlap, x0=x0)
        if mw < window:
            mask[:, mw:] = 0
        Image.fromarray(mask).save(out_mask / f"{sid}.png")
        with slices_index.open("a", encoding="utf-8") as f:
            f.write(
                f"{sid}\t{song_id}\t{order}\t{x0}\t{x1}\t{width}\t{t0:.6f}\t{t1:.6f}\n"
            )
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=_WS / "train" / "datasets" / "sd_strip_slices",
        help="Final sliced training dataset",
    )
    ap.add_argument(
        "--strips-dir",
        type=Path,
        default=_WS / "train" / "datasets" / "sd_strips",
        help="Intermediate full-track strips",
    )
    ap.add_argument("--unified", type=Path, default=_WS / "data" / "unified.jsonl")
    ap.add_argument("--split", default="train")
    ap.add_argument(
        "--exclude-golden",
        type=Path,
        default=_WS / "train" / "outputs" / "v09" / "golden" / "manifest.json",
    )
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument(
        "--keep-strips",
        action="store_true",
        help="Keep full-track strip PNGs after slicing (default: delete each strip)",
    )
    ap.add_argument("--genre-chunks", type=Path, default=DEFAULT_GENRE_CHUNKS)
    ap.add_argument("--chart-style", type=Path, default=DEFAULT_CHART_STYLE)
    args = ap.parse_args()

    if args.overlap < 0 or args.overlap >= args.window:
        raise SystemExit("bad --overlap")

    exclude = load_golden_ids(args.exclude_golden) if args.exclude_golden.is_file() else set()
    rows = [r for r in iter_unified(args.unified, split=args.split) if r["id"] not in exclude]
    if args.limit:
        rows = rows[: args.limit]

    strips_dir = args.strips_dir
    out = args.out
    cond_dir = out / "conditioning"
    tgt_dir = out / "target"
    mask_dir = out / "mask"
    index_path = strips_dir / "index.txt"

    if args.clean:
        for p in (strips_dir, out):
            if p.exists():
                shutil.rmtree(p)

    strips_dir.mkdir(parents=True, exist_ok=True)
    for d in (cond_dir, tgt_dir, mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    song_to_uuid = load_index(index_path) if args.resume else {}
    genre_index = load_jsonl_index(args.genre_chunks)
    style_index = load_jsonl_index(args.chart_style)
    slices_index = out / "slices.tsv"
    if args.clean or not slices_index.is_file():
        slices_index.write_text(
            "uuid\tsong_id\torder\tx0\tx1\twidth\tt0\tt1\n", encoding="utf-8"
        )

    cell_w = PRESET["cell_w"]
    cell_h = PRESET["cell_h"]
    mel_h = PRESET["mel_h"]

    (out / "README.txt").write_text(
        "Two-step strip dataset\n"
        f"  cell={cell_w}x{cell_h} mel_h={mel_h}\n"
        f"  window={args.window} overlap={args.overlap}\n"
        "  conditioning/  mel crops\n"
        "  target/         chart crops + .txt prompts (track XX%-YY%)\n"
        "  mask/           black=keep overlap, white=inpaint\n"
        "  slices.tsv      uuid → song_id, order, x0/x1 (for stitch)\n"
        f"  strips cache: {strips_dir}\n",
        encoding="utf-8",
    )

    print(
        f"tracks={len(rows)} excl_golden={len(exclude)} "
        f"window={args.window} overlap={args.overlap} "
        f"strips={strips_dir} out={out}",
        flush=True,
    )

    ok = 0
    skipped = 0
    failed = 0
    n_slices = 0
    t0 = time.time()

    # count existing slices for resume skip: if strip exists and we already sliced,
    # mark via strips/{uuid}.done
    for i, rec in enumerate(rows):
        sid = rec["id"]
        tag = f"[{i + 1}/{len(rows)}]"
        sample_uuid = song_to_uuid.get(sid)
        if sample_uuid is None:
            sample_uuid = str(uuid.uuid4())

        done_mark = strips_dir / f"{sample_uuid}.done"
        mel_path = strips_dir / f"{sample_uuid}_sd_mel.png"
        chart_path = strips_dir / f"{sample_uuid}_sd_chart.png"

        if args.resume and done_mark.is_file():
            skipped += 1
            if sid not in song_to_uuid:
                append_index(index_path, sample_uuid, sid)
                song_to_uuid[sid] = sample_uuid
            continue

        audio = _ROOT / str(rec.get("audio_path", "")).replace("\\", "/")
        tja = _ROOT / str(rec.get("tja_path", "")).replace("\\", "/")
        if not audio.is_file() or not tja.is_file():
            failed += 1
            print(f"{tag} SKIP missing files", flush=True)
            continue

        offset = float(rec.get("offset") or 0.0)
        try:
            if args.resume and mel_path.is_file() and chart_path.is_file():
                mel_img = np.asarray(Image.open(mel_path).convert("RGB"))
                chart_img = np.asarray(Image.open(chart_path).convert("RGB"))
            else:
                mel_img, chart_img, _mask, meta = render_one(
                    song_id=sid,
                    audio_path=audio,
                    gt_tja=tja,
                    offset_sec=offset,
                    size=1024,
                    cell_w=cell_w,
                    cell_h=cell_h,
                    row_h=cell_h * len(COURSES),
                    layout="strip_split",
                    rec=rec,
                    mel_h=mel_h,
                )
                assert mel_img is not None and chart_img is not None
                save_png(mel_path, mel_img)
                save_png(chart_path, chart_img)
                _ = meta
        except Exception as e:  # noqa: BLE001
            failed += 1
            safe = sid.encode("ascii", "replace").decode("ascii")
            print(f"{tag} FAIL render {safe}: {e}", flush=True)
            continue

        cap = caption_for_song(
            sid,
            bpm=float(rec["bpm"]) if rec.get("bpm") is not None else None,
            genre_index=genre_index,
            style_index=style_index,
            n_difficulties=len(COURSES),
        )
        base_cap = strip_position_tags(cap["caption"])

        try:
            n = slice_one_strip(
                mel=np.asarray(mel_img),
                chart=np.asarray(chart_img),
                base_cap=base_cap,
                song_id=sid,
                out_cond=cond_dir,
                out_tgt=tgt_dir,
                out_mask=mask_dir,
                slices_index=slices_index,
                window=args.window,
                overlap=args.overlap,
            )
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"{tag} FAIL slice: {e}", flush=True)
            continue

        if sid not in song_to_uuid:
            append_index(index_path, sample_uuid, sid)
            song_to_uuid[sid] = sample_uuid
        done_mark.write_text(f"slices={n}\n", encoding="utf-8")

        if not args.keep_strips:
            for p in (mel_path, chart_path):
                if p.is_file():
                    p.unlink()

        ok += 1
        n_slices += n
        if ok <= 5 or ok % 50 == 0 or i + 1 == len(rows):
            elapsed = time.time() - t0
            print(
                f"{tag} ok={ok} slices={n_slices} fail={failed} skip={skipped} "
                f"{elapsed / 60:.1f}min",
                flush=True,
            )

    elapsed = time.time() - t0
    print(
        f"DONE ok={ok} skipped={skipped} failed={failed} slices={n_slices} "
        f"in {elapsed / 60:.1f}min -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
