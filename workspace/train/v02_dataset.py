"""v0.2 dataset: 16× multiplex per grid chunk (4 scratch + 12 ref pairs)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import N_STAGES, STAGES, STAGE_TO_IDX
from .dataset import ChartChunkDataset, UNIFIED_PATH, _tensors_from_npz_row
from .v01_labels import accumulate_v01_counts, remap_label_indices, v01_class_weights
from .v02_pairs import V02_VARIANTS, decode_variant, ref_condition_from_v01_labels


@dataclass(frozen=True)
class ChunkGroup:
    cache_path: Path | None
    song_id: str
    chunk_idx: int
    rows: dict[int, int]  # stage_idx -> npz row or ram sample idx
    chart_times: np.ndarray | None = None


class V02ChartTransformDataset(Dataset):
    """
    One physical grid chunk → 16 training examples (same mel):
      variants 0–3: mode A, target D ∈ {Easy, Normal, Hard, Oni}
      variants 4–15: mode B, each ordered pair (R, D), R ≠ D
    """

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
            stages=STAGES,
            root=root,
            mel_frames=mel_frames,
            unified_path=unified_path,
            storage=storage,  # type: ignore[arg-type]
        )
        self.groups = self._build_groups()
        self.note_class_weights = self._class_weights()

    def _build_groups(self) -> list[ChunkGroup]:
        groups: dict[tuple, dict[int, int]] = {}

        if self.base.storage == "mmap":
            chunk_idx_cache: dict[str, np.ndarray] = {}
            path_song: dict[str, str] = {}
            for ref in self.base.refs:
                path = str(ref.cache_path)
                path_song[path] = ref.song_id
                if path not in chunk_idx_cache:
                    with np.load(ref.cache_path, mmap_mode="r", allow_pickle=False) as z:
                        chunk_idx_cache[path] = np.asarray(z["chunk_idx"])
                cidx = int(chunk_idx_cache[path][ref.row])
                key = (path, cidx)
                groups.setdefault(key, {})[ref.stage] = ref.row
            self._path_song = path_song
        else:
            for i, s in enumerate(self.base.samples):
                key = (s.song_id, s.chunk_idx)
                groups.setdefault(key, {})[s.stage] = i

        out: list[ChunkGroup] = []
        for key, rows in groups.items():
            if len(rows) != N_STAGES:
                continue
            if self.base.storage == "mmap":
                path = Path(key[0])
                song_id = self._path_song[key[0]]
                out.append(ChunkGroup(cache_path=path, song_id=song_id, chunk_idx=int(key[1]), rows=rows))
            else:
                sid, cidx = key
                out.append(ChunkGroup(cache_path=None, song_id=str(sid), chunk_idx=int(cidx), rows=rows))
        return out

    def _class_weights(self) -> torch.Tensor:
        counts = np.zeros(3, dtype=np.float64)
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
        return len(self.groups) * V02_VARIANTS

    def _load_row(self, group: ChunkGroup, stage: int) -> dict[str, torch.Tensor]:
        if self.base.storage == "mmap":
            assert group.cache_path is not None
            z = self.base._get_npz(group.cache_path)
            return _tensors_from_npz_row(z, group.rows[stage])
        s = self.base.samples[group.rows[stage]]
        return {
            "mel": torch.from_numpy(s.mel),
            "slot_mel": torch.from_numpy(s.slot_mel),
            "slot_onset": torch.from_numpy(s.slot_onset),
            "slot_beat_idx": torch.from_numpy(s.slot_beat_idx),
            "position_frac": torch.tensor(s.position_frac, dtype=torch.float32),
            "style_vec": torch.from_numpy(s.style_vec),
            "section_id": torch.tensor(s.section_id, dtype=torch.long),
            "stage": torch.tensor(s.stage, dtype=torch.long),
            "condition_mask": torch.from_numpy(s.condition_mask),
            "condition_types": torch.from_numpy(s.condition_types),
            "note_labels": torch.from_numpy(s.note_labels),
            "gogo_labels": torch.from_numpy(s.gogo_labels),
            "scroll_labels": torch.from_numpy(s.scroll_labels),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        gidx = idx // V02_VARIANTS
        variant = idx % V02_VARIANTS
        mode_a, ref_stage, tgt_stage = decode_variant(variant)
        group = self.groups[gidx]

        item = self._load_row(group, tgt_stage)
        tgt = torch.from_numpy(remap_label_indices(item["note_labels"].numpy()))
        item["note_labels"] = tgt
        item["stage"] = torch.tensor(tgt_stage, dtype=torch.long)

        if mode_a:
            item["condition_mask"] = torch.zeros_like(item["condition_mask"])
            item["condition_types"] = torch.zeros_like(item["condition_types"])
            item["ref_stage"] = torch.tensor(-1, dtype=torch.long)
            item["mode_a"] = torch.tensor(1, dtype=torch.float32)
        else:
            ref_item = self._load_row(group, ref_stage)
            ref_lbl = torch.from_numpy(remap_label_indices(ref_item["note_labels"].numpy()))
            mask, types = ref_condition_from_v01_labels(ref_lbl)
            item["condition_mask"] = mask
            item["condition_types"] = types
            item["ref_stage"] = torch.tensor(ref_stage, dtype=torch.long)
            item["mode_a"] = torch.tensor(0, dtype=torch.float32)

        return item

    def chart_times_at(self, idx: int) -> np.ndarray:
        gidx = idx // V02_VARIANTS
        _, _, tgt = decode_variant(idx % V02_VARIANTS)
        group = self.groups[gidx]
        if self.base.storage == "mmap":
            z = self.base._get_npz(group.cache_path)
            return np.asarray(z["chart_times"][group.rows[tgt]], dtype=np.float32)
        return self.base.samples[group.rows[tgt]].chart_times

    def song_id_at(self, idx: int) -> str:
        return self.groups[idx // V02_VARIANTS].song_id

    def stage_at(self, idx: int) -> int:
        return decode_variant(idx % V02_VARIANTS)[2]

    @property
    def storage(self) -> str:
        return self.base.storage

    @property
    def n_chunks(self) -> int:
        return len(self.groups)
