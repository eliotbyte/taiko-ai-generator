"""Chart-only fingerprints per 8-beat chunk (mapper style, BPM/genre neutralized)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from preprocess.chart_chunks import BEATS_PER_CHUNK, beat_chunks

STANDARD_DIFFS = ("Easy", "Normal", "Hard", "Oni")
DIFF_RANK = {d: i for i, d in enumerate(STANDARD_DIFFS)}
LOWER_DIFF = {"Normal": "Easy", "Hard": "Normal", "Oni": "Hard"}

NOTE_TYPES = (
    "DON",
    "KA",
    "DON_BIG",
    "KA_BIG",
    "ROLL_START",
    "ROLL_BIG_START",
    "BALLOON_START",
    "ROLL_END",
    "BALLOON_BIG_START",
    "DON_2P",
    "KA_2P",
    "HIDDEN",
)

DON_LIKE = frozenset({"DON", "DON_BIG", "DON_2P"})
KA_LIKE = frozenset({"KA", "KA_BIG", "KA_2P"})
BIG_LIKE = frozenset({"DON_BIG", "KA_BIG", "ROLL_BIG_START", "BALLOON_BIG_START"})
ROLL_START = frozenset({"ROLL_START", "ROLL_BIG_START"})
ROLL_LIKE = frozenset({"ROLL_START", "ROLL_BIG_START", "ROLL_END"})
BALLOON_LIKE = frozenset({"BALLOON_START", "BALLOON_BIG_START"})
HAND_LIKE = frozenset({"DON_2P", "KA_2P"})

CHUNK_FEATURE_NAMES = (
    "nps_beats",
    "don_ratio",
    "ka_ratio",
    "big_ratio",
    "roll_ratio",
    "balloon_ratio",
    "gogo_ratio",
    "scroll_std",
    "scroll_mean",
    "mean_ioi_beats",
    "ioi_std_beats",
    "stream_rate",
    "jack_rate",
    "alt_rate",
    "burst_rate",
    "sparse_rate",
    "hidden_ratio",
    "roll_start_ratio",
    "hand_ratio",
    "streak_max_norm",
)

SONG_FEATURE_NAMES = (
    "cascade_overlap",
    "density_vs_lower",
    "level_norm",
)

# v1 alias
FEATURE_NAMES = CHUNK_FEATURE_NAMES

NOTESDESIGNER_RE = re.compile(r"^NOTESDESIGNER\d*\s*:\s*(.+)$", re.I | re.M)


def parse_notes_designer(tja_text: str) -> str | None:
    for line in tja_text.splitlines():
        m = NOTESDESIGNER_RE.match(line.strip())
        if m:
            name = m.group(1).strip()
            if name:
                return name
    return None


def events_in_window(
    events: list[dict], t_start: float, t_end: float
) -> list[dict]:
    return [e for e in events if t_start <= e["time"] < t_end]


def _ioi_beats(times: list[float], bpm: float) -> list[float]:
    if len(times) < 2 or bpm <= 0:
        return []
    beat_sec = 60.0 / bpm
    return [(t2 - t1) / beat_sec for t1, t2 in zip(times, times[1:])]


def _max_same_type_streak(types: list[str]) -> int:
    if not types:
        return 0
    best = cur = 1
    for i in range(1, len(types)):
        if types[i] == types[i - 1]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def chunk_features(events: list[dict], bpm: float) -> np.ndarray:
    n = len(events)
    if n == 0:
        return np.zeros(len(CHUNK_FEATURE_NAMES), dtype=np.float32)

    types = [e["type"] for e in events]
    n_don = sum(1 for t in types if t in DON_LIKE)
    n_ka = sum(1 for t in types if t in KA_LIKE)
    n_big = sum(1 for t in types if t in BIG_LIKE)
    n_roll = sum(1 for t in types if t in ROLL_LIKE)
    n_balloon = sum(1 for t in types if t in BALLOON_LIKE)
    n_gogo = sum(1 for e in events if e.get("gogo"))
    n_hidden = sum(1 for t in types if t == "HIDDEN")
    n_roll_start = sum(1 for t in types if t in ROLL_START)
    n_hand = sum(1 for t in types if t in HAND_LIKE)

    scrolls = [float(e.get("scroll", 1.0)) for e in events]
    scroll_std = float(np.std(scrolls)) if len(scrolls) > 1 else 0.0
    scroll_mean = float(np.mean(scrolls))

    times = sorted(e["time"] for e in events)
    iois = _ioi_beats(times, bpm)
    mean_ioi = float(np.mean(iois)) if iois else 0.0
    std_ioi = float(np.std(iois)) if len(iois) > 1 else 0.0

    stream = jack = alt = burst = sparse = 0
    if len(times) >= 2:
        beat_sec = 60.0 / bpm
        for i in range(1, len(times)):
            ioi = (times[i] - times[i - 1]) / beat_sec
            if 0.15 < ioi < 0.35:
                stream += 1
            if ioi < 0.35 and types[i] == types[i - 1]:
                jack += 1
            if ioi < 0.28:
                burst += 1
            if ioi > 1.0:
                sparse += 1
            if types[i] in DON_LIKE and types[i - 1] in KA_LIKE:
                alt += 1
            elif types[i] in KA_LIKE and types[i - 1] in DON_LIKE:
                alt += 1
        denom = len(times) - 1
        stream /= denom
        jack /= denom
        alt /= denom
        burst /= denom
        sparse /= denom

    streak = _max_same_type_streak(types) / max(n, 1)

    return np.array(
        [
            n / BEATS_PER_CHUNK,
            n_don / n,
            n_ka / n,
            n_big / n,
            n_roll / n,
            n_balloon / n,
            n_gogo / n,
            scroll_std,
            scroll_mean,
            mean_ioi,
            std_ioi,
            stream,
            jack,
            alt,
            burst,
            sparse,
            n_hidden / n,
            n_roll_start / n,
            n_hand / n,
            streak,
        ],
        dtype=np.float32,
    )


def song_level_features(rec: dict, difficulty: str) -> np.ndarray:
    diffs = rec.get("difficulties") or {}
    diff = diffs.get(difficulty) or {}
    co = rec.get("cascade_overlap") or {}

    cascade_key = {
        "Normal": "easy_in_normal",
        "Hard": "normal_in_hard",
        "Oni": "hard_in_oni",
    }.get(difficulty)
    cascade = float(co.get(cascade_key, 0.0)) if cascade_key else 0.0

    lower = LOWER_DIFF.get(difficulty)
    n_here = int(diff.get("note_count") or 0)
    n_low = int((diffs.get(lower) or {}).get("note_count") or 0) if lower else n_here
    density_ratio = n_here / max(n_low, 1)

    level = float(diff.get("level") or 5) / 10.0

    return np.array([cascade, density_ratio, level], dtype=np.float32)


def song_diff_chunk_matrix(
    rec: dict, difficulty: str
) -> tuple[list[dict], np.ndarray]:
    diff = rec.get("difficulties", {}).get(difficulty)
    if not diff:
        return [], np.zeros((0, len(CHUNK_FEATURE_NAMES)), dtype=np.float32)

    bpm = float(rec["bpm"])
    duration = float(rec.get("duration_sec") or 0.0)
    chunks = beat_chunks(
        duration_sec=duration,
        offset=float(rec["offset"]),
        bpm=bpm,
    )
    events = diff.get("events") or []
    rows: list[np.ndarray] = []
    meta: list[dict] = []
    for ch in chunks:
        win = events_in_window(events, ch["t_start"], ch["t_end"])
        feat = chunk_features(win, bpm)
        rows.append(feat)
        meta.append({**ch, "n_events": len(win)})
    if not rows:
        return meta, np.zeros((0, len(CHUNK_FEATURE_NAMES)), dtype=np.float32)
    return meta, np.vstack(rows)


def aggregate_song_vector(
    chunk_mat: np.ndarray,
    song_feats: np.ndarray,
    *,
    use_std: bool = True,
) -> np.ndarray:
    if chunk_mat.size == 0:
        chunk_part = np.zeros(
            len(CHUNK_FEATURE_NAMES) * (2 if use_std else 1), dtype=np.float32
        )
    elif use_std:
        chunk_part = np.concatenate(
            [chunk_mat.mean(axis=0), chunk_mat.std(axis=0)]
        ).astype(np.float32)
    else:
        chunk_part = chunk_mat.mean(axis=0).astype(np.float32)
    return np.concatenate([chunk_part, song_feats]).astype(np.float32)


def full_feature_dim(*, use_std: bool = True) -> int:
    n_chunk = len(CHUNK_FEATURE_NAMES) * (2 if use_std else 1)
    return n_chunk + len(SONG_FEATURE_NAMES)


def bpm_bin(bpm: float) -> int:
    return int(min(max(bpm, 60.0), 300.0) // 20)


def normalize_matrix(
    X: np.ndarray,
    bpm_bins: np.ndarray,
    groups: list[str],
    *,
    n_bpm_bins: int = 12,
    n_groups: int = 20,
    zscore_bpm: bool = True,
    demean_group: bool = True,
) -> np.ndarray:
    out = X.copy()
    if zscore_bpm:
        for j in range(X.shape[1]):
            col = out[:, j]
            for b in range(n_bpm_bins):
                mask = bpm_bins == b
                if mask.sum() < 5:
                    continue
                m, s = col[mask].mean(), col[mask].std()
                if s > 1e-6:
                    col[mask] = (col[mask] - m) / s
            out[:, j] = col

    if demean_group:
        arr = np.array([g or "unknown" for g in groups], dtype=object)
        for g in _top_groups(arr, n_groups):
            mask = arr == g
            if mask.sum() < 5:
                continue
            for j in range(out.shape[1]):
                out[mask, j] -= out[mask, j].mean()
    return out


def _top_groups(labels: np.ndarray, k: int) -> list[str]:
    uniq, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    return [str(uniq[i]) for i in order[:k]]


def pca_transform(
    X: np.ndarray, n_components: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    n_components = min(n_components, X.shape[1], max(X.shape[0] - 1, 1))
    Xc = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    W = vt[:n_components].T
    return (Xc @ W).astype(np.float32), W.astype(np.float32)


def kmeans(
    X: np.ndarray,
    k: int,
    *,
    seed: int = 42,
    max_iter: int = 100,
    n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n = len(X)
    if n == 0:
        return (
            np.array([], dtype=np.int64),
            np.zeros((k, X.shape[1]), dtype=np.float32),
            0.0,
        )
    k = min(k, n)
    best_labels = best_centers = None
    best_inertia = float("inf")
    for init in range(n_init):
        centers = X[rng.choice(n, k, replace=False)].copy()
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(max_iter):
            dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = dist.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                mask = labels == j
                if mask.any():
                    centers[j] = X[mask].mean(axis=0)
        inertia = float(((X - centers[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    assert best_labels is not None and best_centers is not None
    return best_labels, best_centers.astype(np.float32), best_inertia


def cluster_purity(labels: np.ndarray, groups: list[str | None]) -> dict[str, Any]:
    labeled = [(lbl, g) for lbl, g in zip(labels, groups) if g]
    if not labeled:
        return {"n_labeled": 0, "macro_purity": 0.0, "kuboken_purity": 0.0}
    from collections import Counter, defaultdict

    by_designer: dict[str, Counter] = defaultdict(Counter)
    for lbl, g in labeled:
        by_designer[g][int(lbl)] += 1
    rows = []
    purities_weighted = []
    kuboken_purity = 0.0
    for designer, cnt in sorted(by_designer.items(), key=lambda x: -sum(x[1].values())):
        total = sum(cnt.values())
        top_cluster, top_n = cnt.most_common(1)[0]
        purity = top_n / total
        rows.append(
            {
                "designer": designer,
                "n": total,
                "top_cluster": top_cluster,
                "purity": round(purity, 3),
            }
        )
        if total >= 3:
            purities_weighted.append((purity, total))
        if designer == "Kuboken":
            kuboken_purity = purity
    macro = (
        sum(p * w for p, w in purities_weighted) / sum(w for _, w in purities_weighted)
        if purities_weighted
        else 0.0
    )
    return {
        "n_labeled": len(labeled),
        "macro_purity": round(macro, 3),
        "kuboken_purity": round(kuboken_purity, 3),
        "by_designer": rows,
    }
