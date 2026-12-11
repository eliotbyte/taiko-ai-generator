"""v0.1 dataset wrapper: Normal-only chunks, 3-class note labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import N_V01_CLASSES, STAGE_TO_IDX, V01_STAGE
from .dataset import ChartChunkDataset, UNIFIED_PATH
from .v01_labels import (
    accumulate_v01_counts,
    remap_label_indices,
    v01_class_weights,
)


class V01ChartDataset(Dataset):
    """Normal difficulty, REST/DON/KA labels remapped from cached 13-class chunks."""

    def __init__(
        self,
        song_ids: list[str],
        *,
        root: Path | None = None,
        mel_frames: int = 64,
        unified_path: Path = UNIFIED_PATH,
        storage: str = "mmap",
    ) -> None:
        self.base = ChartChunkDataset(
            song_ids,
            stages=(V01_STAGE,),
            root=root,
            mel_frames=mel_frames,
            unified_path=unified_path,
            storage=storage,  # type: ignore[arg-type]
        )
        self.note_class_weights = self._class_weights()

    def _class_weights(self) -> torch.Tensor:
        counts = np.zeros(N_V01_CLASSES, dtype=np.float64)
        if self.base.storage == "mmap":
            seen: set[str] = set()
            for ref in self.base.refs:
                key = str(ref.cache_path)
                if key in seen:
                    continue
                seen.add(key)
                accumulate_v01_counts(ref.cache_path, counts)
        else:
            for s in self.base.samples:
                for lbl in remap_label_indices(s.note_labels):
                    counts[int(lbl)] += 1.0
        return v01_class_weights(counts)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.base[idx]
        item["note_labels"] = torch.from_numpy(
            remap_label_indices(item["note_labels"].numpy())
        )
        item["stage"] = torch.tensor(STAGE_TO_IDX[V01_STAGE], dtype=torch.long)
        return item

    def chart_times_at(self, idx: int) -> np.ndarray:
        return self.base.chart_times_at(idx)

    def song_id_at(self, idx: int) -> str:
        return self.base.song_id_at(idx)

    def stage_at(self, idx: int) -> int:
        return STAGE_TO_IDX[V01_STAGE]

    @property
    def storage(self) -> str:
        return self.base.storage

    @property
    def refs(self):
        return self.base.refs

    @property
    def samples(self):
        return self.base.samples
