#!/usr/bin/env python3
"""
Mapper chart style: per-chunk fingerprints -> neutralize -> PCA -> k-means.

Output: workspace/data/chart_style.jsonl
Report: reports/mapper_style.md

  python workspace/build_chart_style.py --ablation   # pick best config
  python workspace/build_chart_style.py              # use defaults / --k etc.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_WORKSPACE = _ROOT / "workspace"
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from chart_parser import read_tja_text  # noqa: E402
from preprocess.chart_fingerprint import (  # noqa: E402
    CHUNK_FEATURE_NAMES,
    SONG_FEATURE_NAMES,
    STANDARD_DIFFS,
    aggregate_song_vector,
    bpm_bin,
    cluster_purity,
    kmeans,
    normalize_matrix,
    parse_notes_designer,
    pca_transform,
    song_diff_chunk_matrix,
    song_level_features,
)

UNIFIED = _WORKSPACE / "data" / "unified.jsonl"
GENRE = _WORKSPACE / "data" / "genre_chunks.jsonl"
OUT = _WORKSPACE / "data" / "chart_style.jsonl"
REPORT = _ROOT / "reports" / "mapper_style.md"
ABLATION_REPORT = _ROOT / "reports" / "mapper_style_ablation.md"
BACKEND = "chart_fingerprint_v2"


@dataclass
class ClusterConfig:
    k: int = 16
    pca: int = 20
    cluster_diff: str = "Normal"
    use_std: bool = True
    zscore_bpm: bool = True
    demean_genre: bool = False
    demean_pack: bool = True
    group: str = "pack"  # pack | genre | none


def load_genre_top1() -> dict[str, list[str | None]]:
    by_id: dict[str, dict[int, str]] = {}
    if not GENRE.is_file():
        return {}
    with GENRE.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("backend") != "essentia_msd_musicnn":
                continue
            chunks = {}
            for ch in row.get("chunks") or []:
                top3 = ch.get("top3") or []
                if top3:
                    chunks[int(ch["chunk_idx"])] = top3[0]["label"]
            by_id[row["id"]] = chunks
    out: dict[str, list[str | None]] = {}
    for sid, chmap in by_id.items():
        if not chmap:
            out[sid] = []
            continue
        max_idx = max(chmap)
        out[sid] = [chmap.get(i) for i in range(max_idx + 1)]
    return out


def dominant_genre(chunk_tags: list[str | None]) -> str:
    tags = [t for t in chunk_tags if t]
    if not tags:
        return "unknown"
    return Counter(tags).most_common(1)[0][0]


def load_unified() -> list[dict]:
    rows = []
    seen: set[str] = set()
    with UNIFIED.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["id"] in seen:
                continue
            seen.add(rec["id"])
            rows.append(rec)
    return rows


def build_song_row(
    rec: dict,
    genre_chunks: list[str | None],
    *,
    use_std: bool,
) -> dict:
    tja_path = _ROOT / rec["tja_path"].replace("\\", "/")
    designer = None
    if tja_path.is_file():
        designer = parse_notes_designer(read_tja_text(tja_path))

    diffs_out: dict[str, dict] = {}
    for diff in STANDARD_DIFFS:
        chunk_meta, mat = song_diff_chunk_matrix(rec, diff)
        if mat.size == 0:
            continue
        song_feats = song_level_features(rec, diff)
        vec = aggregate_song_vector(mat, song_feats, use_std=use_std)
        chunk_rows = []
        for i, ch in enumerate(chunk_meta):
            g = genre_chunks[i] if i < len(genre_chunks) else None
            chunk_rows.append(
                {
                    "chunk_idx": ch["chunk_idx"],
                    "t_start": ch["t_start"],
                    "t_end": ch["t_end"],
                    "n_events": ch["n_events"],
                    "genre_top1": g,
                    "features": {
                        name: round(float(mat[i, j]), 4)
                        for j, name in enumerate(CHUNK_FEATURE_NAMES)
                    },
                }
            )
        fp_mean = mat.mean(axis=0)
        fp_std = mat.std(axis=0) if len(mat) > 1 else np.zeros(len(CHUNK_FEATURE_NAMES))
        diffs_out[diff] = {
            "n_chunks": len(chunk_rows),
            "fp_mean": {
                name: round(float(fp_mean[j]), 4)
                for j, name in enumerate(CHUNK_FEATURE_NAMES)
            },
            "fp_std": {
                name: round(float(fp_std[j]), 4) for j, name in enumerate(CHUNK_FEATURE_NAMES)
            },
            "song_features": {
                name: round(float(song_feats[j]), 4)
                for j, name in enumerate(SONG_FEATURE_NAMES)
            },
            "fp_vector": [round(float(v), 4) for v in vec],
            "chunks": chunk_rows,
        }

    return {
        "schema_version": 2,
        "id": rec["id"],
        "backend": BACKEND,
        "bpm": rec["bpm"],
        "has_bpmchange": rec.get("has_bpmchange", False),
        "pack": rec.get("pack"),
        "notes_designer": designer,
        "dominant_genre": dominant_genre(genre_chunks),
        "cascade_overlap": rec.get("cascade_overlap"),
        "difficulties": diffs_out,
    }


def group_labels(songs: list[dict], cfg: ClusterConfig) -> list[str]:
    if cfg.group == "none":
        return ["all"] * len(songs)
    if cfg.group == "pack":
        return [str(s.get("pack") or "unknown") for s in songs]
    return [str(s.get("dominant_genre") or "unknown") for s in songs]


def run_clustering(
    songs: list[dict],
    cfg: ClusterConfig,
) -> tuple[np.ndarray, np.ndarray, dict, list[int]]:
    idx_map: list[int] = []
    X_list: list[np.ndarray] = []
    bpm_bins: list[int] = []
    designers: list[str | None] = []

    for i, song in enumerate(songs):
        d = song["difficulties"].get(cfg.cluster_diff)
        if not d:
            continue
        idx_map.append(i)
        X_list.append(np.array(d["fp_vector"], dtype=np.float32))
        bpm_bins.append(bpm_bin(float(song["bpm"])))
        designers.append(song.get("notes_designer"))

    X = np.vstack(X_list)
    groups = group_labels([songs[i] for i in idx_map], cfg)
    demean = (cfg.demean_pack and cfg.group == "pack") or (
        cfg.demean_genre and cfg.group == "genre"
    )
    X_norm = normalize_matrix(
        X,
        np.array(bpm_bins),
        groups,
        zscore_bpm=cfg.zscore_bpm,
        demean_group=demean,
    )
    Z, _ = pca_transform(X_norm, n_components=cfg.pca)
    labels, _, _ = kmeans(Z, cfg.k, n_init=15)
    purity = cluster_purity(labels, designers)
    return labels, Z, purity, idx_map


def score_purity(purity: dict) -> float:
    """Primary: Kuboken; secondary: macro over designers with n>=3."""
    return purity.get("kuboken_purity", 0.0) * 2.0 + purity.get("macro_purity", 0.0)


def ablation_grid() -> list[ClusterConfig]:
    configs: list[ClusterConfig] = []
    for k in (12, 16, 20):
        for cluster_diff in ("Normal", "Hard", "Oni"):
            for demean_pack in (True, False):
                for demean_genre in (False, True):
                    if demean_pack and demean_genre:
                        continue
                    for use_std in (True, False):
                        for zscore_bpm in (True, False):
                            group = (
                                "pack"
                                if demean_pack
                                else ("genre" if demean_genre else "none")
                            )
                            configs.append(
                                ClusterConfig(
                                    k=k,
                                    pca=20,
                                    cluster_diff=cluster_diff,
                                    use_std=use_std,
                                    zscore_bpm=zscore_bpm,
                                    demean_pack=demean_pack,
                                    demean_genre=demean_genre,
                                    group=group,
                                )
                            )
    return configs


def write_report(
    cfg: ClusterConfig,
    purity: dict,
    idx_map: list[int],
    labels: np.ndarray,
    *,
    ablation_rows: list[dict] | None = None,
) -> None:
    cluster_sizes = Counter(int(labels[i]) for i in range(len(labels)))
    lines = [
        "# Mapper style clustering — STEP_10",
        "",
        f"**Backend:** `{BACKEND}`  ",
        f"**Songs clustered:** {len(idx_map)} (on `{cfg.cluster_diff}`)  ",
        f"**K:** {cfg.k}, **PCA:** {cfg.pca}",
        "",
        "## Config",
        "",
        f"- chunk mean+std: `{cfg.use_std}`",
        f"- BPM z-score: `{cfg.zscore_bpm}`",
        f"- demean group: `{cfg.group}`",
        "",
        "## Chunk features",
        "",
        ", ".join(f"`{n}`" for n in CHUNK_FEATURE_NAMES),
        "",
        "## Song-level features",
        "",
        ", ".join(f"`{n}`" for n in SONG_FEATURE_NAMES),
        "",
        "## Cluster sizes",
        "",
        "| cluster | n |",
        "|---------|---:|",
    ]
    for c in sorted(cluster_sizes):
        lines.append(f"| {c} | {cluster_sizes[c]} |")

    lines.extend(
        [
            "",
            "## NOTESDESIGNER validation",
            "",
            f"Labeled: **{purity.get('n_labeled', 0)}** | "
            f"macro purity (n≥3): **{purity.get('macro_purity', 0)}** | "
            f"Kuboken: **{purity.get('kuboken_purity', 0)}**",
            "",
            "| designer | n | top_cluster | purity |",
            "|----------|---:|-------------|-------:|",
        ]
    )
    for row in purity.get("by_designer", []):
        lines.append(
            f"| {row['designer']} | {row['n']} | {row['top_cluster']} | {row['purity']} |"
        )

    if ablation_rows:
        lines.extend(["", "## Ablation top 10", ""])
        lines.append("| score | kuboken | macro | k | diff | std | bpm_z | group |")
        lines.append("|------:|--------:|------:|--:|------|----:|------:|-------|")
        for r in ablation_rows[:10]:
            lines.append(
                f"| {r['score']:.3f} | {r['kuboken']:.3f} | {r['macro']:.3f} | "
                f"{r['k']} | {r['diff']} | {r['std']} | {r['bpm_z']} | {r['group']} |"
            )

    lines.append(f"\nOutput: `{OUT.relative_to(_ROOT).as_posix()}`\n")
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--pca", type=int, default=20)
    parser.add_argument("--cluster-diff", default="Normal", choices=STANDARD_DIFFS)
    parser.add_argument("--no-std", action="store_true")
    parser.add_argument("--no-bpm-z", action="store_true")
    parser.add_argument("--demean-genre", action="store_true")
    parser.add_argument("--no-demean-pack", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()

    genre_by_song = load_genre_top1()
    records = load_unified()

    if args.ablation:
        # build with std=True first; rebuild best with its use_std
        base_songs = [
            build_song_row(r, genre_by_song.get(r["id"], []), use_std=True)
            for r in records
        ]
        also_std_false: dict[str, list[dict]] = {}

        results: list[tuple[float, ClusterConfig, dict, np.ndarray, list[int]]] = []
        grid = ablation_grid()
        print(f"Ablation: {len(grid)} configs...", flush=True)
        for i, cfg in enumerate(grid):
            if not cfg.use_std:
                key = json.dumps(cfg.__dict__, sort_keys=True)
                if key not in also_std_false:
                    also_std_false[key] = [
                        build_song_row(r, genre_by_song.get(r["id"], []), use_std=False)
                        for r in records
                    ]
                songs = also_std_false[key]
            else:
                songs = base_songs
            labels, Z, purity, idx_map = run_clustering(songs, cfg)
            sc = score_purity(purity)
            results.append((sc, cfg, purity, Z, idx_map))
            if (i + 1) % 20 == 0:
                print(f"  [{i+1}/{len(grid)}]", flush=True)

        results.sort(key=lambda x: -x[0])
        best_sc, best_cfg, _, _, _ = results[0]
        if not best_cfg.use_std:
            songs = also_std_false[json.dumps(best_cfg.__dict__, sort_keys=True)]
        else:
            songs = base_songs
        labels, best_Z, best_purity, best_idx = run_clustering(songs, best_cfg)

        ablation_rows = []
        for sc, cfg, purity, _, _ in results[:10]:
            ablation_rows.append(
                {
                    "score": sc,
                    "kuboken": purity.get("kuboken_purity", 0),
                    "macro": purity.get("macro_purity", 0),
                    "k": cfg.k,
                    "diff": cfg.cluster_diff,
                    "std": cfg.use_std,
                    "bpm_z": cfg.zscore_bpm,
                    "group": cfg.group,
                }
            )
        ABLATION_REPORT.write_text(
            json.dumps(ablation_rows, indent=2), encoding="utf-8"
        )
        cfg = best_cfg
        print(
            f"Best: k={cfg.k} diff={cfg.cluster_diff} std={cfg.use_std} "
            f"bpm_z={cfg.zscore_bpm} group={cfg.group} "
            f"kuboken={best_purity.get('kuboken_purity')} "
            f"macro={best_purity.get('macro_purity')}",
            flush=True,
        )
    else:
        cfg = ClusterConfig(
            k=args.k,
            pca=args.pca,
            cluster_diff=args.cluster_diff,
            use_std=not args.no_std,
            zscore_bpm=not args.no_bpm_z,
            demean_genre=args.demean_genre,
            demean_pack=not args.no_demean_pack,
            group=(
                "genre"
                if args.demean_genre
                else ("none" if args.no_demean_pack else "pack")
            ),
        )
        songs = [
            build_song_row(r, genre_by_song.get(r["id"], []), use_std=cfg.use_std)
            for r in records
        ]
        labels, best_Z, best_purity, best_idx = run_clustering(songs, cfg)
        ablation_rows = None

    for row_i, song_i in enumerate(best_idx):
        songs[song_i]["style_cluster"] = int(labels[row_i])
        songs[song_i]["style_vec"] = [round(float(v), 4) for v in best_Z[row_i]]
        songs[song_i]["cluster_config"] = cfg.__dict__
        songs[song_i]["cluster_difficulty"] = cfg.cluster_diff

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in songs),
        encoding="utf-8",
    )
    write_report(cfg, best_purity, best_idx, labels, ablation_rows=ablation_rows)

    print(f"Wrote {len(songs)} songs -> {OUT}", flush=True)
    print(f"Report -> {REPORT}", flush=True)
    if best_purity.get("by_designer"):
        for row in best_purity["by_designer"][:5]:
            print(
                f"  {row['designer']}: cluster {row['top_cluster']} "
                f"purity {row['purity']} (n={row['n']})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
