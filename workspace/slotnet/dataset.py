"""Song selection and window sampling over the slotnet cache."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import CACHE_DIR, COURSES

# Alignment gate per song on the cache's spectral-flux z. Flux z runs lower than the librosa
# onset z of check_alignment.py; 0.8 here ~ 1.0 there (200-song comparison, 2026-12-12).
Z_MIN = 0.8
LOST_MAX = 0.05  # max share of hits that did not snap to the 16th grid, per course
CTX_FRAMES = 24  # audio frames kept on each side of a window (~240 ms)
MAX_FRAMES = 2400  # cap a training window at ~24 s of audio: VRAM grows with frames, not slots


@dataclass(frozen=True)
class Item:
    key: str
    course: int


def load_index(cache_dir: Path = CACHE_DIR) -> list[dict]:
    return json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))["rows"]


def course_ok(row: dict, course: str) -> bool:
    lost = row["lost"].get(course)
    return bool(row["has"].get(course)) and lost is not None and lost <= LOST_MAX


def select(rows: list[dict], split: str) -> list[dict]:
    """split: 'train' | 'val' | 'holdout' | 'golden'. Bad alignment excluded everywhere."""
    good = [r for r in rows if r["z"] is not None and r["z"] >= Z_MIN]
    if split == "holdout":
        return [r for r in good if r["holdout"]]
    if split == "golden":
        return [r for r in good if r["golden"]]
    return [r for r in good if not r["holdout"] and r["split"] == split]


def items_for(rows: list[dict], courses: tuple[str, ...] = COURSES) -> list[Item]:
    return [Item(r["key"], COURSES.index(c)) for r in rows for c in courses if course_ok(r, c)]


class SongStore:
    """Lazily opened, memory-mapped per-song arrays."""

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.dir = cache_dir
        self._mel: dict[str, np.ndarray] = {}
        self._grid: dict[str, dict[str, np.ndarray]] = {}

    def mel(self, key: str) -> np.ndarray:
        if key not in self._mel:
            self._mel[key] = np.load(self.dir / key / "mel.npy", mmap_mode="r")
        return self._mel[key]

    def grid(self, key: str) -> dict[str, np.ndarray]:
        if key not in self._grid:
            with np.load(self.dir / key / "grid.npz") as z:
                self._grid[key] = {k: z[k] for k in z.files}
        return self._grid[key]


def make_window(store: SongStore, item: Item, s0: int, s1: int) -> dict[str, torch.Tensor]:
    g = store.grid(item.key)
    mel = store.mel(item.key)
    frames = g["frames"][s0:s1].astype(np.int64)
    f0 = max(0, int(frames[0]) - CTX_FRAMES)
    f1 = min(len(mel), int(frames[-1]) + CTX_FRAMES + 1)
    return {
        "mel": torch.from_numpy(np.asarray(mel[f0:f1], dtype=np.float32)),
        "slot_frame": torch.from_numpy(frames - f0),
        "subdiv": torch.from_numpy(g["subdiv"][s0:s1].astype(np.int64)),
        "beat": torch.from_numpy(g["beat"][s0:s1].astype(np.int64)),
        "log_bpm": torch.from_numpy(np.log(g["bpm"][s0:s1] / 120.0).astype(np.float32)),
        "labels": torch.from_numpy(g["labels"][item.course, s0:s1].astype(np.int64)),
        "course": torch.tensor(item.course, dtype=torch.long),
    }


class WindowDataset(Dataset):
    """Random windows of `window` slots from (song, course) items."""

    def __init__(self, items: list[Item], store: SongStore, *, window: int = 256, samples_per_epoch: int = 20000, seed: int = 0):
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
            labels = self.store.grid(item.key)["labels"][item.course]
            n = len(labels)
            w = min(self.window, n)
            s0 = rng.randrange(0, n - w + 1)
            frames = self.store.grid(item.key)["frames"]
            s1 = s0 + int(np.searchsorted(frames[s0 : s0 + w], frames[s0] + MAX_FRAMES, side="right"))
            if (labels[s0:s1] > 0).any():
                return make_window(self.store, item, s0, s1)
        return make_window(self.store, item, s0, s1)


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    b = len(batch)
    t_max = max(x["mel"].shape[0] for x in batch)
    s_max = max(x["labels"].shape[0] for x in batch)
    out = {
        "mel": torch.zeros(b, t_max, batch[0]["mel"].shape[1]),
        "slot_frame": torch.zeros(b, s_max, dtype=torch.long),
        "subdiv": torch.zeros(b, s_max, dtype=torch.long),
        "beat": torch.zeros(b, s_max, dtype=torch.long),
        "log_bpm": torch.zeros(b, s_max),
        "labels": torch.full((b, s_max), -1, dtype=torch.long),
        "slot_mask": torch.zeros(b, s_max, dtype=torch.bool),  # True = real slot
        "course": torch.stack([x["course"] for x in batch]),
    }
    for i, x in enumerate(batch):
        t, s = x["mel"].shape[0], x["labels"].shape[0]
        out["mel"][i, :t] = x["mel"]
        for k in ("slot_frame", "subdiv", "beat", "log_bpm", "labels"):
            out[k][i, :s] = x[k]
        out["slot_mask"][i, :s] = True
    return out
