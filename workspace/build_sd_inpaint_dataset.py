#!/usr/bin/env python3
"""Build an SD inpaint training dataset from unified train split.

Excludes golden eval tracks. Reuses render_sd_chart_images.split_w8 layout.

Filenames are UUID v4 (not song titles). Mapping lives in root ``id_map.json``.

Layout (kohya ControlNet / Diffusers-friendly)::

    <out>/
      README.md
      dataset.toml
      id_map.json               # uuid -> song id / title / paths
      metadata.jsonl
      target/
        {uuid}.png              # OUTPUT / GT chart
        {uuid}.txt              # prompt
      conditioning/
        {uuid}.png              # INPUT mel
      mask/
        {uuid}.png              # white=inpaint

Usage
-----
  python workspace/build_sd_inpaint_dataset.py --limit 2 --out workspace/train/datasets/sd_inpaint_smoke
  python workspace/build_sd_inpaint_dataset.py --out workspace/train/datasets/sd_inpaint_split_w8 --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from render_sd_chart_images import (  # noqa: E402
    COURSES,
    render_one,
    save_png,
)
from sd_captions import (  # noqa: E402
    DEFAULT_CHART_STYLE,
    DEFAULT_GENRE_CHUNKS,
    caption_for_song,
    load_jsonl_index,
)

PRESETS = {
    "split_w8": {"cell_w": 8, "cell_h": 8, "row_h": 32, "layout": "split_pair", "size": 1024},
}

README = """# Taiko SD inpaint dataset

## Filenames

Samples are named with **UUID v4** (e.g. `3f1a…png`), not song titles.
See root `id_map.json` for `uuid → song id / title`.

## Files per sample (same basename = uuid)

| path | role |
|------|------|
| `target/{uuid}.png` | **output / GT** — chart on black |
| `target/{uuid}.txt` | **prompt** — booru tags |
| `conditioning/{uuid}.png` | **input** — mel features |
| `mask/{uuid}.png` | **mask** — white = inpaint |

## Kohya

```toml
[[datasets.subsets]]
image_dir = "target"
caption_extension = ".txt"
conditioning_data_dir = "conditioning"
```
"""

DATASET_TOML = """\
[general]
flip_aug = false
color_aug = false
resolution = [1024, 1024]

[[datasets]]
batch_size = 1
enable_bucket = false

  [[datasets.subsets]]
  image_dir = "TARGET_DIR"
  caption_extension = ".txt"
  conditioning_data_dir = "COND_DIR"
  num_repeats = 1
"""

ID_MAP_NAME = "id_map.json"


def load_golden_ids(golden_manifest: Path) -> set[str]:
    if not golden_manifest.is_file():
        return set()
    data = json.loads(golden_manifest.read_text(encoding="utf-8"))
    return {e["id"] for e in data if e.get("id")}


def iter_unified(unified: Path, *, split: str) -> list[dict]:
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


def load_id_map(path: Path) -> dict[str, dict]:
    """uuid → entry. Also builds reverse song_id → uuid via scan."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "by_uuid" in data:
        return {str(k): v for k, v in data["by_uuid"].items()}
    if isinstance(data, dict):
        # flat uuid -> entry
        return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    return {}


def save_id_map(path: Path, by_uuid: dict[str, dict]) -> None:
    by_song = {v["song_id"]: k for k, v in by_uuid.items() if v.get("song_id")}
    payload = {
        "version": 1,
        "by_uuid": by_uuid,
        "by_song_id": by_song,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def sample_complete(out: Path, sample_uuid: str) -> bool:
    return (
        (out / "target" / f"{sample_uuid}.png").is_file()
        and (out / "target" / f"{sample_uuid}.txt").is_file()
        and (out / "conditioning" / f"{sample_uuid}.png").is_file()
        and (out / "mask" / f"{sample_uuid}.png").is_file()
    )


def uuid_for_song(by_uuid: dict[str, dict], song_id: str) -> str | None:
    for u, entry in by_uuid.items():
        if entry.get("song_id") == song_id:
            return u
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out",
        type=Path,
        default=_WS / "train" / "datasets" / "sd_inpaint_split_w8",
    )
    ap.add_argument("--unified", type=Path, default=_WS / "data" / "unified.jsonl")
    ap.add_argument("--split", default="train", help="unified split to export (default: train)")
    ap.add_argument(
        "--exclude-golden",
        type=Path,
        default=_WS / "train" / "outputs" / "v09" / "golden" / "manifest.json",
        help="Exclude these song ids (golden eval). Pass NONE to disable.",
    )
    ap.add_argument("--preset", choices=list(PRESETS), default="split_w8")
    ap.add_argument("--genre-chunks", type=Path, default=DEFAULT_GENRE_CHUNKS)
    ap.add_argument("--chart-style", type=Path, default=DEFAULT_CHART_STYLE)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Reuse uuid from id_map; skip complete samples")
    ap.add_argument(
        "--clean",
        action="store_true",
        help="Delete out/target, conditioning, mask, metadata, id_map before building",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    preset = PRESETS[args.preset]
    size = int(preset["size"])
    cell_w = int(preset["cell_w"])
    cell_h = int(preset["cell_h"])
    row_h = int(preset["row_h"])
    layout = str(preset["layout"])

    exclude: set[str] = set()
    if args.exclude_golden and str(args.exclude_golden).upper() not in {"", "NUL", "NONE", "NULL"}:
        exclude = load_golden_ids(args.exclude_golden)

    rows = iter_unified(args.unified, split=args.split)
    rows = [r for r in rows if r["id"] not in exclude]
    if args.limit:
        rows = rows[: args.limit]

    genre_index = load_jsonl_index(args.genre_chunks)
    style_index = load_jsonl_index(args.chart_style)

    out = args.out
    target_dir = out / "target"
    cond_dir = out / "conditioning"
    mask_dir = out / "mask"
    id_map_path = out / ID_MAP_NAME

    if args.clean and out.exists() and not args.dry_run:
        for name in ("target", "conditioning", "mask"):
            p = out / name
            if p.is_dir():
                for child in p.iterdir():
                    try:
                        child.unlink()
                    except OSError:
                        pass
        for name in (ID_MAP_NAME, "metadata.jsonl"):
            p = out / name
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        by_uuid: dict[str, dict] = {}
    elif args.resume and not args.clean:
        by_uuid = load_id_map(id_map_path)
    else:
        by_uuid = {}

    if not args.dry_run:
        for d in (target_dir, cond_dir, mask_dir):
            d.mkdir(parents=True, exist_ok=True)
        (out / "README.md").write_text(README, encoding="utf-8")
        toml = DATASET_TOML.replace("TARGET_DIR", str(target_dir.resolve()).replace("\\", "/"))
        toml = toml.replace("COND_DIR", str(cond_dir.resolve()).replace("\\", "/"))
        (out / "dataset.toml").write_text(toml, encoding="utf-8")

    print(
        f"out={out} split={args.split} candidates={len(rows)} "
        f"excluded_golden={len(exclude)} preset={args.preset} "
        f"cell={cell_w}x{cell_h} row_h={row_h} naming=uuid4",
        flush=True,
    )
    if args.dry_run:
        for r in rows[:20]:
            print(f"  would render {r['id']}", flush=True)
        if len(rows) > 20:
            print(f"  ... +{len(rows) - 20} more", flush=True)
        return

    meta_path = out / "metadata.jsonl"
    ok = 0
    skipped = 0
    failed = 0
    t0 = time.time()
    meta_f = meta_path.open("w", encoding="utf-8")

    try:
        for i, rec in enumerate(rows):
            sid = rec["id"]
            tag = f"[{i + 1}/{len(rows)}]"
            sample_uuid = uuid_for_song(by_uuid, sid)
            if sample_uuid is None:
                sample_uuid = str(uuid.uuid4())

            if args.resume and sample_complete(out, sample_uuid):
                skipped += 1
                cap_txt = (target_dir / f"{sample_uuid}.txt").read_text(encoding="utf-8").strip()
                entry = by_uuid.get(sample_uuid) or {
                    "song_id": sid,
                    "title": rec.get("title"),
                    "uuid": sample_uuid,
                }
                by_uuid[sample_uuid] = entry
                meta_f.write(
                    json.dumps(
                        {
                            "uuid": sample_uuid,
                            "id": sid,
                            "conditioning": f"conditioning/{sample_uuid}.png",
                            "mask": f"mask/{sample_uuid}.png",
                            "target": f"target/{sample_uuid}.png",
                            "prompt": cap_txt,
                            "prompt_file": f"target/{sample_uuid}.txt",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue

            audio = _ROOT / str(rec.get("audio_path", "")).replace("\\", "/")
            tja = _ROOT / str(rec.get("tja_path", "")).replace("\\", "/")
            if not audio.is_file() or not tja.is_file():
                failed += 1
                print(f"{tag} SKIP missing files id={sid}", flush=True)
                continue

            offset = float(rec.get("offset") or 0.0)
            try:
                mel_img, chart_img, mask_img, meta = render_one(
                    song_id=sid,
                    audio_path=audio,
                    gt_tja=tja,
                    offset_sec=offset,
                    size=size,
                    cell_w=cell_w,
                    cell_h=cell_h,
                    row_h=row_h,
                    layout=layout,
                    rec=rec,
                )
            except Exception as e:  # noqa: BLE001
                failed += 1
                safe = sid.encode("ascii", "replace").decode("ascii")
                print(f"{tag} FAIL {safe}: {e}", flush=True)
                continue

            assert mel_img is not None and mask_img is not None
            cap = caption_for_song(
                sid,
                bpm=float(rec["bpm"]) if rec.get("bpm") is not None else None,
                genre_index=genre_index,
                style_index=style_index,
                n_difficulties=len(COURSES),
            )
            save_png(cond_dir / f"{sample_uuid}.png", mel_img)
            save_png(target_dir / f"{sample_uuid}.png", chart_img)
            save_png(mask_dir / f"{sample_uuid}.png", mask_img)
            (target_dir / f"{sample_uuid}.txt").write_text(cap["caption"] + "\n", encoding="utf-8")

            by_uuid[sample_uuid] = {
                "uuid": sample_uuid,
                "song_id": sid,
                "title": rec.get("title"),
                "pack": rec.get("pack"),
                "audio_path": rec.get("audio_path"),
                "tja_path": rec.get("tja_path"),
                "bpm": rec.get("bpm"),
                "conditioning": f"conditioning/{sample_uuid}.png",
                "mask": f"mask/{sample_uuid}.png",
                "target": f"target/{sample_uuid}.png",
                "prompt_file": f"target/{sample_uuid}.txt",
                "prompt": cap["caption"],
            }
            # persist map incrementally so crash doesn't lose uuids
            save_id_map(id_map_path, by_uuid)

            row_meta = {
                "uuid": sample_uuid,
                "id": sid,
                "conditioning": f"conditioning/{sample_uuid}.png",
                "mask": f"mask/{sample_uuid}.png",
                "target": f"target/{sample_uuid}.png",
                "prompt": cap["caption"],
                "prompt_file": f"target/{sample_uuid}.txt",
                "bpm": cap.get("bpm"),
                "n_slots": meta.get("n_slots"),
                "n_rows": meta.get("n_rows"),
            }
            meta_f.write(json.dumps(row_meta, ensure_ascii=False) + "\n")
            meta_f.flush()
            ok += 1
            elapsed = time.time() - t0
            rate = ok / elapsed if elapsed > 0 else 0
            print(
                f"{tag} OK {sample_uuid} <- {sid.encode('ascii','replace').decode('ascii')} "
                f"slots={meta.get('n_slots')} | ok={ok} skip={skipped} fail={failed} {rate:.2f}/s",
                flush=True,
            )
            print(f"       caption: {cap['caption']}", flush=True)
    finally:
        meta_f.close()
        if by_uuid:
            save_id_map(id_map_path, by_uuid)

    print(
        f"done out={out} ok={ok} skipped={skipped} failed={failed} "
        f"elapsed={time.time() - t0:.1f}s id_map={id_map_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
