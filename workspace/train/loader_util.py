"""DataLoader defaults tuned for GPU feed (RAM cache + large batch)."""

from __future__ import annotations

import sys

import torch
from torch.utils.data import DataLoader, Dataset

from .constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PREFETCH_FACTOR,
)


def make_train_loader(
    dataset: Dataset,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: torch.device,
    num_workers: int | None = None,
    shuffle: bool = True,
) -> DataLoader:
    if num_workers is None:
        num_workers = DEFAULT_NUM_WORKERS
    pin = device.type == "cuda"
    kwargs: dict = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin,
        "persistent_workers": num_workers > 0,
        # Avoid tiny last batch stalling Ampere occupancy
        "drop_last": shuffle and len(dataset) >= batch_size,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = DEFAULT_PREFETCH_FACTOR
    return DataLoader(dataset, **kwargs)


def log_loader_plan(*, batch_size: int, num_workers: int, storage: str) -> str:
    plat = "win" if sys.platform == "win32" else "unix"
    return (
        f"loader batch={batch_size} workers={num_workers} "
        f"storage={storage} platform={plat} prefetch={DEFAULT_PREFETCH_FACTOR}"
    )
