#!/usr/bin/env python3
"""Stitch sd_strip_slices windows back into full-track mel/chart strips.

Order recovery: file mtime (build wrote track-by-track, window-by-window) +
``track A%-B%`` in captions (percent rewind ⇒ new track).

Example::

  python workspace/stitch_sd_slices.py --limit 5
  python workspace/stitch_sd_slices.py --clean
"""

from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_TRACK_RE = re.compile(r",\s*track\s+(\d+)%-(\d+)%\s*$", re.I)


@dataclass
class SliceRef:
    uuid: str
    mtime: float
    t0: int
    t1: int


def parse_caption(text: str) -> tuple[int, int]:
    t = text.strip()
    m = _TRACK_RE.search(t)
    if not m:
        raise ValueError(f"no track percent in caption: {t[:80]!r}")
    return int(m.group(1)), int(m.group(2))


def load_slices(slices_dir: Path) -> list[SliceRef]:
    tgt = slices_dir / "target"
    out: list[SliceRef] = []
    for txt in tgt.glob("*.txt"):
        uid = txt.stem
        if not (tgt / f"{uid}.png").is_file():
            continue
        if not (slices_dir / "conditioning" / f"{uid}.png").is_file():
            continue
        t0, t1 = parse_caption(txt.read_text(encoding="utf-8"))
        out.append(SliceRef(uuid=uid, mtime=txt.stat().st_mtime_ns, t0=t0, t1=t1))
    out.sort(key=lambda s: (s.mtime, s.t0, s.uuid))
    return out


def split_tracks(slices: list[SliceRef]) -> list[list[SliceRef]]:
    tracks: list[list[SliceRef]] = []
    cur: list[SliceRef] = []
    prev_t0 = -1
    for s in slices:
        if cur and s.t0 < prev_t0:
            tracks.append(cur)
            cur = []
        cur.append(s)
        prev_t0 = s.t0
    if cur:
        tracks.append(cur)
    for tr in tracks:
        tr.sort(key=lambda s: (s.t0, s.mtime, s.uuid))
    return tracks


def stitch_track(
    track: list[SliceRef],
    *,
    slices_dir: Path,
    window: int,
    overlap: int,
    kind: str,
) -> np.ndarray:
    stride = window - overlap
    n = len(track)
    folder = slices_dir / kind
    crops = [
        np.asarray(Image.open(folder / f"{s.uuid}.png").convert("RGB")) for s in track
    ]
    h = crops[0].shape[0]
    for c in crops:
        if c.shape[:2] != (h, window):
            raise ValueError(f"bad crop shape {c.shape}, expected ({h},{window},*)")

    if n == 1:
        width = window
        positions = [0]
    else:
        if track[-1].t1 >= 99 and track[-1].t0 < 100:
            t0f = track[-1].t0 / 100.0
            width = (
                int(round(window / (1.0 - t0f)))
                if t0f < 0.999
                else (n - 1) * stride + window
            )
            width = max(width, (n - 1) * stride + window)
        else:
            width = (n - 1) * stride + window
        positions = [i * stride for i in range(n - 1)]
        positions.append(max(0, width - window))
        width = max(width, positions[-1] + window)

    canvas = np.zeros((h, width, 3), dtype=np.uint8)
    for i, crop in enumerate(crops):
        x0 = positions[i]
        x1 = x0 + window
        if i == 0:
            canvas[:, x0:x1] = crop
        else:
            keep = min(overlap, window)
            canvas[:, x0 + keep : x1] = crop[:, keep:]
            if keep > 0 and canvas[:, x0 : x0 + keep].max() == 0:
                canvas[:, x0 : x0 + keep] = crop[:, :keep]
    return canvas


def load_song_ids(index_path: Path) -> list[str]:
    if not index_path.is_file():
        return []
    ids: list[str] = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            ids.append(parts[1])
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--slices-dir",
        type=Path,
        default=Path("workspace/train/datasets/sd_strip_slices"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("workspace/train/datasets/sd_strips_stitched"),
    )
    ap.add_argument(
        "--strips-index",
        type=Path,
        default=Path("workspace/train/datasets/sd_strips/index.txt"),
    )
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    if args.clean and args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    slices = load_slices(args.slices_dir)
    tracks = split_tracks(slices)
    song_ids = load_song_ids(args.strips_index)

    print(
        f"slices={len(slices)} tracks={len(tracks)} "
        f"song_ids={len(song_ids)} out={args.out}",
        flush=True,
    )
    align_names = bool(song_ids) and len(song_ids) == len(tracks)
    if song_ids and not align_names:
        print(
            f"WARN: song_ids ({len(song_ids)}) != tracks ({len(tracks)}); "
            f"using track_XXXX names",
            flush=True,
        )

    use_tracks = tracks[: args.limit] if args.limit else tracks
    index_lines: list[str] = []

    for i, track in enumerate(use_tracks):
        if align_names:
            sid = song_ids[i]
        elif args.limit and song_ids and i < len(song_ids):
            # limit smoke: still try index prefix if counts were close
            sid = song_ids[i]
        else:
            sid = f"track_{i:04d}"

        stem = sid.replace("/", "__").replace("\\", "__")
        mel = stitch_track(
            track,
            slices_dir=args.slices_dir,
            window=args.window,
            overlap=args.overlap,
            kind="conditioning",
        )
        chart = stitch_track(
            track,
            slices_dir=args.slices_dir,
            window=args.window,
            overlap=args.overlap,
            kind="target",
        )
        Image.fromarray(mel).save(args.out / f"{stem}_sd_mel.png")
        Image.fromarray(chart).save(args.out / f"{stem}_sd_chart.png")
        (args.out / f"{stem}_info.txt").write_text(
            f"song_id\t{sid}\n"
            f"windows\t{len(track)}\n"
            f"mel_WxH\t{mel.shape[1]}x{mel.shape[0]}\n"
            f"chart_WxH\t{chart.shape[1]}x{chart.shape[0]}\n"
            f"t0_t1\t{track[0].t0}-{track[-1].t1}\n",
            encoding="utf-8",
        )
        index_lines.append(f"{stem}\t{sid}\t{len(track)}\t{mel.shape[1]}")
        if i < 5 or (i + 1) % 100 == 0 or i + 1 == len(use_tracks):
            print(
                f"[{i + 1}/{len(use_tracks)}] {sid[:55]} "
                f"win={len(track)} w={mel.shape[1]}",
                flush=True,
            )

    (args.out / "index.txt").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"done stitched={len(use_tracks)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
