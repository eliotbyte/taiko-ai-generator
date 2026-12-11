"""v0.3 dataset: consecutive chunk sequences with past-chunk labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import CONTEXT_SEQ_LEN, SLOTS_PER_CHUNK
from .dataset import UNIFIED_PATH, _tensors_from_npz_row
from .v01_dataset import V01ChartDataset
from .v01_labels import remap_label_indices, v01_class_weights
from .v02_pairs import ref_condition_from_v01_labels


@dataclass(frozen=True)
class SongChunkRun:
    cache_path: Path
    song_id: str
    rows: list[int]  # npz rows sorted by chunk_idx


def _past_from_labels(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return ref_condition_from_v01_labels(labels)


class SongContextSequenceDataset(Dataset):
    """
    Returns (T,) sequences of consecutive Normal chunks from one song.
    Each step carries GT past labels from the previous chunk (teacher forcing).
    """

    TENSOR_KEYS = (
        "mel",
        "slot_mel",
        "slot_onset",
        "slot_beat_idx",
        "position_frac",
        "style_vec",
        "section_id",
        "stage",
        "condition_mask",
        "condition_types",
        "note_labels",
        "gogo_labels",
        "scroll_labels",
        "past_mask",
        "past_types",
    )

    def __init__(
        self,
        song_ids: list[str],
        *,
        seq_len: int = CONTEXT_SEQ_LEN,
        root: Path | None = None,
        unified_path: Path = UNIFIED_PATH,
        storage: str = "mmap",
    ) -> None:
        self.seq_len = seq_len
        self.base = V01ChartDataset(
            song_ids,
            root=root,
            unified_path=unified_path,
            storage=storage,  # type: ignore[arg-type]
        )
        self.runs = self._build_runs()
        self.sequences: list[tuple[int, int]] = []
        for ri, run in enumerate(self.runs):
            n = len(run.rows)
            for start in range(max(0, n - seq_len + 1)):
                self.sequences.append((ri, start))
        self.note_class_weights = self.base.note_class_weights

    def _build_runs(self) -> list[SongChunkRun]:
        chunk_idx_cache: dict[str, np.ndarray] = {}
        path_song: dict[str, str] = {}
        by_path: dict[str, list[tuple[int, int]]] = {}

        if self.base.storage != "mmap":
            by_song: dict[str, list[tuple[int, int]]] = {}
            for i, s in enumerate(self.base.samples):
                by_song.setdefault(s.song_id, []).append((s.chunk_idx, i))
            runs: list[SongChunkRun] = []
            for sid, pairs in by_song.items():
                pairs.sort(key=lambda x: x[0])
                runs.append(
                    SongChunkRun(
                        cache_path=Path("."),
                        song_id=sid,
                        rows=[p[1] for p in pairs],
                    )
                )
            return runs

        for ref in self.base.refs:
            path = str(ref.cache_path)
            path_song[path] = ref.song_id
            if path not in chunk_idx_cache:
                with np.load(ref.cache_path, mmap_mode="r", allow_pickle=False) as z:
                    chunk_idx_cache[path] = np.asarray(z["chunk_idx"])
            cidx = int(chunk_idx_cache[path][ref.row])
            by_path.setdefault(path, []).append((cidx, ref.row))

        runs = []
        for path, pairs in by_path.items():
            pairs.sort(key=lambda x: x[0])
            runs.append(
                SongChunkRun(
                    cache_path=Path(path),
                    song_id=path_song[path],
                    rows=[p[1] for p in pairs],
                )
            )
        return runs

    def __len__(self) -> int:
        return len(self.sequences)

    def _load_row(self, run: SongChunkRun, row: int) -> dict[str, torch.Tensor]:
        if self.base.storage == "mmap":
            z = self.base.base._get_npz(run.cache_path)
            item = _tensors_from_npz_row(z, row)
        else:
            s = self.base.samples[row]
            item = {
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
        item["note_labels"] = torch.from_numpy(
            remap_label_indices(item["note_labels"].numpy())
        )
        return item

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        run_i, start = self.sequences[idx]
        run = self.runs[run_i]
        steps: list[dict[str, torch.Tensor]] = []
        prev_lbl = torch.zeros(SLOTS_PER_CHUNK, dtype=torch.long)

        for off in range(self.seq_len):
            row = run.rows[start + off]
            item = self._load_row(run, row)
            pm, pt = _past_from_labels(prev_lbl)
            item["past_mask"] = pm
            item["past_types"] = pt
            steps.append(item)
            prev_lbl = item["note_labels"]

        out: dict[str, torch.Tensor] = {}
        for key in self.TENSOR_KEYS:
            if key == "position_frac":
                out[key] = torch.stack([s[key] for s in steps])
            elif key in ("section_id", "stage"):
                out[key] = torch.stack([s[key] for s in steps])
            else:
                out[key] = torch.stack([s[key] for s in steps])
        out["song_id"] = run.song_id  # str, collate skips or custom
        return out

    @property
    def storage(self) -> str:
        return self.base.storage
