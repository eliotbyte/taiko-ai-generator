"""Song selection and window sampling over the slotnet tick cache."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import CACHE_DIR, COURSES, FPS, MAX_BEAT, MAX_LEVEL, MERT_DIR, N_CLASSES

# Alignment gate per song on the cache's spectral-flux z. Flux z runs lower than the librosa
# onset z of check_alignment.py; 0.8 here ~ 1.0 there (200-song comparison, 2026-12-12).
Z_MIN = 0.8
OFFGRID_MAX = 0.01  # max share of notes snapped off the 48-tick grid, per course
CTX_FRAMES = 24  # audio frames kept on each side of a window (~240 ms)
MAX_FRAMES = 2400  # cap a training window at ~24 s of audio: VRAM grows with frames
MERT_FPS = 75.0
MERT_OFFS = np.array([-1, 0, 1])  # MERT frames (13.3 ms) gathered around each tick

# Chart style: whole-course statistics the model can be conditioned on (oracle from the GT chart
# in training; per course+level defaults, or user knobs, at generation time).
STYLE_NAMES = ("log_density", "ka_share", "eighth_share", "sixteenth_share", "big_share", "sustain_rate")
STYLE_DIM = len(STYLE_NAMES)
_POS_GROUP = np.array([0, 4, 4, 2, 3, 4, 1, 4, 3, 2, 4, 4])  # 0 beat, 1 8th, 2 16th, 3 triplet, 4 other

# Course cascade: each course may see the chart of the next harder one ("ref" input). In the
# dataset 94-96% of a course's hits sit on a hit of the next harder course. Oni and Edit (Ura)
# have no reference. REF_NONE = reference unknown / not given.
HIGHER = {"Easy": "Normal", "Normal": "Hard", "Hard": "Oni"}
REF_NONE = N_CLASSES
GOGO_UNK = 2  # gogo input: 0 off, 1 on, 2 unknown
REF_TOL_FRAMES = 2  # courses may sit on different measure grids: match ticks by audio frame


def map_by_frame(src_frames: np.ndarray, src_labels: np.ndarray, dst_frames: np.ndarray, tol: int = REF_TOL_FRAMES) -> np.ndarray:
    """Labels of one course moved onto another course's ticks: each event goes to the dst tick
    nearest in audio frames (within tol); everything else is REST."""
    out = np.zeros(len(dst_frames), dtype=np.int64)
    ev = np.flatnonzero(np.asarray(src_labels) > 0)
    if not len(ev) or not len(dst_frames):
        return out
    f = np.asarray(src_frames, dtype=np.int64)[ev]
    dst = np.asarray(dst_frames, dtype=np.int64)
    j = np.clip(np.searchsorted(dst, f), 1, len(dst) - 1)
    j = np.where(np.abs(dst[j - 1] - f) <= np.abs(dst[j] - f), j - 1, j)
    ok = np.abs(dst[j] - f) <= tol
    out[j[ok]] = np.asarray(src_labels)[ev[ok]]
    return out


def chart_style(labels: np.ndarray, pos: np.ndarray) -> np.ndarray:
    lab = np.asarray(labels)
    valid = lab >= 0
    beats = max(1.0, valid.sum() / 12.0)
    hit = (lab >= 1) & (lab <= 4)
    n = max(1, int(hit.sum()))
    g = _POS_GROUP[np.asarray(pos)[hit]]
    return np.array([
        np.log1p(hit.sum() / beats),
        np.isin(lab[hit], (2, 4)).sum() / n,
        (g == 1).sum() / n,
        (g >= 2).sum() / n,
        np.isin(lab[hit], (3, 4)).sum() / n,
        np.isin(lab, (5, 6, 7, 8)).sum() / beats * 16,  # roll/balloon heads per 4 bars
    ], dtype=np.float32)


@dataclass(frozen=True)
class Item:
    key: str
    course: int
    level: int = 0  # 0 = unknown

    @property
    def name(self) -> str:
        return COURSES[self.course]


def load_index(cache_dir: Path = CACHE_DIR) -> list[dict]:
    return json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))["rows"]


def course_ok(row: dict, course: str) -> bool:
    c = row["courses"].get(course)
    return bool(
        c
        and c["notes"] > 0
        and c["roundtrip_ok"]
        and c["lost"] == 0
        and c["offgrid"] <= OFFGRID_MAX * c["notes"]
    )


def select(rows: list[dict], split: str) -> list[dict]:
    """split: 'train' | 'val' | 'holdout' | 'golden'. Bad alignment excluded everywhere."""
    good = [r for r in rows if r["z"] is not None and r["z"] >= Z_MIN]
    if split == "holdout":
        return [r for r in good if r["holdout"]]
    if split == "golden":
        return [r for r in good if r["golden"]]
    return [r for r in good if not r["holdout"] and r["split"] == split]


def items_for(rows: list[dict], courses: tuple[str, ...] = COURSES) -> list[Item]:
    return [
        Item(r["key"], COURSES.index(c), min(max(int(r["courses"][c].get("level") or 0), 0), MAX_LEVEL))
        for r in rows
        for c in courses
        if course_ok(r, c)
    ]


class SongStore:
    """Lazily opened, memory-mapped per-song arrays."""

    def __init__(self, cache_dir: Path = CACHE_DIR, mert_dir: Path | None = None) -> None:
        self.dir = cache_dir
        self.mert_dir = mert_dir  # set → windows carry MERT features ("mert")
        self.style_mode = "oracle"  # "oracle": GT chart stats | "default": style_table | "none"
        self.style_table: dict[str, list[float]] = {}  # "course:level" or "course" → style vector
        self._style: dict[tuple[str, int], np.ndarray] = {}
        self._mel: dict[str, np.ndarray] = {}
        self._mert: dict[str, np.ndarray] = {}
        self._grid: dict[str, dict[str, np.ndarray]] = {}
        self.ref_mode = "gt"  # "gt": next harder course from the cache | "none"
        self.gogo_mode = "gt"  # "gt" | "none"
        # generated charts used instead of the GT: (key, course name) -> labels on that course's grid
        self.ref_override: dict[tuple[str, str], np.ndarray] = {}
        self.gogo_override: dict[tuple[str, str], np.ndarray] = {}
        self._ref: dict[tuple[str, int], np.ndarray] = {}

    def mert(self, key: str) -> np.ndarray:
        if key not in self._mert:
            self._mert[key] = np.load(self.mert_dir / f"{key}.npy", mmap_mode="r")
        return self._mert[key]

    def mel(self, key: str) -> np.ndarray:
        if key not in self._mel:
            self._mel[key] = np.load(self.dir / key / "mel.npy", mmap_mode="r")
        return self._mel[key]

    def grid(self, key: str) -> dict[str, np.ndarray]:
        if key not in self._grid:
            with np.load(self.dir / key / "grid.npz") as z:
                self._grid[key] = {k: z[k] for k in z.files}
        return self._grid[key]

    def arr(self, item: Item, field: str) -> np.ndarray:
        return self.grid(item.key)[f"{item.name}_{field}"]

    def ref(self, item: Item) -> np.ndarray:
        """Per tick label of the next harder course (REF_NONE where there is none)."""
        n = len(self.arr(item, "labels"))
        hi = HIGHER.get(item.name)
        g = self.grid(item.key)
        if self.ref_mode == "none" or hi is None or (f"{hi}_labels" not in g and (item.key, hi) not in self.ref_override):
            return np.full(n, REF_NONE, dtype=np.int64)
        src = self.ref_override.get((item.key, hi))
        if src is not None:
            return map_by_frame(g[f"{hi}_frames"], src, self.arr(item, "frames"))
        k = (item.key, item.course)
        if k not in self._ref:
            self._ref[k] = map_by_frame(g[f"{hi}_frames"], g[f"{hi}_labels"], self.arr(item, "frames"))
        return self._ref[k]

    def gogo(self, item: Item) -> np.ndarray:
        o = self.gogo_override.get((item.key, item.name))
        if o is not None:
            return o.astype(np.int64)
        n = len(self.arr(item, "labels"))
        if self.gogo_mode == "none" or f"{item.name}_gogo" not in self.grid(item.key):
            return np.full(n, GOGO_UNK, dtype=np.int64)
        return self.arr(item, "gogo").astype(np.int64)

    def style(self, item: Item) -> tuple[np.ndarray, bool]:
        if self.style_mode == "oracle":
            k = (item.key, item.course)
            if k not in self._style:
                self._style[k] = chart_style(self.arr(item, "labels"), self.arr(item, "pos"))
            return self._style[k], True
        if self.style_mode == "default":
            v = self.style_table.get(f"{item.name}:{item.level}") or self.style_table.get(item.name)
            if v is not None:
                return np.asarray(v, dtype=np.float32), True
        return np.zeros(STYLE_DIM, dtype=np.float32), False


def style_table(store: SongStore, items: list[Item]) -> dict[str, list[float]]:
    """Median style per course and per course:level (levels with >= 20 charts)."""
    by: dict[str, list[np.ndarray]] = {}
    for it in items:
        v = chart_style(store.arr(it, "labels"), store.arr(it, "pos"))
        by.setdefault(it.name, []).append(v)
        by.setdefault(f"{it.name}:{it.level}", []).append(v)
    return {k: np.median(np.stack(v), 0).round(4).tolist() for k, v in by.items() if len(v) >= 20 or ":" not in k}


def make_window(store: SongStore, item: Item, s0: int, s1: int) -> dict[str, torch.Tensor]:
    mel = store.mel(item.key)
    frames = store.arr(item, "frames")[s0:s1].astype(np.int64)
    f0 = max(0, int(frames[0]) - CTX_FRAMES)
    f1 = min(len(mel), int(frames[-1]) + CTX_FRAMES + 1)
    w = {
        "mel": torch.from_numpy(np.asarray(mel[f0:f1], dtype=np.float32)),
        "slot_frame": torch.from_numpy(frames - f0),
        "pos": torch.from_numpy(store.arr(item, "pos")[s0:s1].astype(np.int64)),
        "beat": torch.from_numpy(np.minimum(store.arr(item, "beat")[s0:s1], MAX_BEAT - 1).astype(np.int64)),
        "log_bpm": torch.from_numpy(np.log(np.clip(store.arr(item, "bpm")[s0:s1], 1.0, None) / 120.0).astype(np.float32)),
        "labels": torch.from_numpy(store.arr(item, "labels")[s0:s1].astype(np.int64)),
        "course": torch.tensor(item.course, dtype=torch.long),
        "level": torch.tensor(item.level, dtype=torch.long),
        "ref": torch.from_numpy(store.ref(item)[s0:s1]),
        "gogo": torch.from_numpy(store.gogo(item)[s0:s1]),
    }
    sv, known = store.style(item)
    w["style"] = torch.from_numpy(sv)
    w["style_known"] = torch.tensor(known)
    if store.mert_dir is not None:
        h = store.mert(item.key)  # [T75, L, 768] float16
        mi = np.round(frames / FPS * MERT_FPS).astype(np.int64)
        lo = max(0, int(mi[0]) - 1)
        hi = min(len(h), int(mi[-1]) + 2)
        blk = np.asarray(h[lo:hi])
        idx = np.clip(mi[:, None] + MERT_OFFS[None] - lo, 0, len(blk) - 1)
        w["mert"] = torch.from_numpy(blk[idx])  # [S, 3, L, 768] float16
    return w


def augment(mel: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Gain (whole-clip level shift), random spectral tilt, up to 2 frequency masks."""
    m = mel.clone()
    m += rng.uniform(-0.3, 0.3)
    tilt = rng.uniform(-0.3, 0.3)
    m += tilt * torch.linspace(-1, 1, m.shape[1])
    for _ in range(rng.randint(0, 2)):
        w = rng.randint(1, 10)
        f0 = rng.randint(0, m.shape[1] - w)
        m[:, f0 : f0 + w] = m.mean()
    return m


class WindowDataset(Dataset):
    """Random windows of up to `window` ticks (and MAX_FRAMES audio) from (song, course) items."""

    def __init__(self, items: list[Item], store: SongStore, *, window: int = 768, samples_per_epoch: int = 20000, seed: int = 0, aug: bool = False):
        self.aug = aug
        self.items = items
        self.store = store
        self.window = window
        self.n = samples_per_epoch
        self.seed = seed

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = random.Random((self.seed, idx, torch.initial_seed()).__hash__())
        for _ in range(20):
            item = self.items[rng.randrange(len(self.items))]
            labels = self.store.arr(item, "labels")
            n = len(labels)
            w = min(self.window, n)
            s0 = rng.randrange(0, n - w + 1)
            frames = self.store.arr(item, "frames")
            s1 = s0 + int(np.searchsorted(frames[s0 : s0 + w], frames[s0] + MAX_FRAMES, side="right"))
            if (labels[s0:s1] > 0).any():
                w = make_window(self.store, item, s0, s1)
                if self.aug:
                    w["mel"] = augment(w["mel"], rng)
                return w
        return make_window(self.store, item, s0, s1)


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    b = len(batch)
    t_max = max(x["mel"].shape[0] for x in batch)
    s_max = max(x["labels"].shape[0] for x in batch)
    out = {
        "mel": torch.zeros(b, t_max, batch[0]["mel"].shape[1]),
        "slot_frame": torch.zeros(b, s_max, dtype=torch.long),
        "pos": torch.zeros(b, s_max, dtype=torch.long),
        "beat": torch.zeros(b, s_max, dtype=torch.long),
        "log_bpm": torch.zeros(b, s_max),
        "labels": torch.full((b, s_max), -1, dtype=torch.long),
        "ref": torch.full((b, s_max), REF_NONE, dtype=torch.long),
        "gogo": torch.full((b, s_max), GOGO_UNK, dtype=torch.long),
        "slot_mask": torch.zeros(b, s_max, dtype=torch.bool),  # True = real tick
        "course": torch.stack([x["course"] for x in batch]),
        "level": torch.stack([x["level"] for x in batch]),
        "style": torch.stack([x["style"] for x in batch]),
        "style_known": torch.stack([x["style_known"] for x in batch]),
    }
    if "mert" in batch[0]:
        out["mert"] = torch.zeros(b, s_max, *batch[0]["mert"].shape[1:], dtype=torch.float16)
    for i, x in enumerate(batch):
        t, s = x["mel"].shape[0], x["labels"].shape[0]
        if "mert" in x:
            out["mert"][i, :s] = x["mert"]
        out["mel"][i, :t] = x["mel"]
        for k in ("slot_frame", "pos", "beat", "log_bpm", "labels", "ref", "gogo"):
            if k in x:
                out[k][i, :s] = x[k]
        out["slot_mask"][i, :s] = True
    return out
