"""Song selection and window sampling over the slotnet tick cache."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import CACHE_DIR, COURSES, FPS, MAX_BEAT, MAX_LEVEL, MERT_DIR

# Alignment gate per song on the cache's spectral-flux z. Flux z runs lower than the librosa
# onset z of check_alignment.py; 0.8 here ~ 1.0 there (200-song comparison, 2026-12-12).
Z_MIN = 0.8
OFFGRID_MAX = 0.01  # max share of notes snapped off the 48-tick grid, per course
CTX_FRAMES = 24  # audio frames kept on each side of a window (~240 ms)
MAX_FRAMES = 2400  # cap a training window at ~24 s of audio: VRAM grows with frames
MERT_FPS = 75.0
MERT_OFFS = np.array([-1, 0, 1])  # MERT frames (13.3 ms) gathered around each tick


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
        self._mel: dict[str, np.ndarray] = {}
        self._mert: dict[str, np.ndarray] = {}
        self._grid: dict[str, dict[str, np.ndarray]] = {}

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
    }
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
        "slot_mask": torch.zeros(b, s_max, dtype=torch.bool),  # True = real tick
        "course": torch.stack([x["course"] for x in batch]),
        "level": torch.stack([x["level"] for x in batch]),
    }
    if "mert" in batch[0]:
        out["mert"] = torch.zeros(b, s_max, *batch[0]["mert"].shape[1:], dtype=torch.float16)
    for i, x in enumerate(batch):
        t, s = x["mel"].shape[0], x["labels"].shape[0]
        if "mert" in x:
            out["mert"][i, :s] = x["mert"]
        out["mel"][i, :t] = x["mel"]
        for k in ("slot_frame", "pos", "beat", "log_bpm", "labels"):
            out[k][i, :s] = x[k]
        out["slot_mask"][i, :s] = True
    return out
