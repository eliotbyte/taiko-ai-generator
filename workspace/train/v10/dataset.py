"""v10 dataset: ChartChunkDataset + slot metadata for SlotFeatureEncoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..constants import SUBDIV_PER_BEAT, V01_STAGE
from ..dataset import ChartChunkDataset, UNIFIED_PATH, load_unified_index
from ..mert_cache import cache_path as mert_cache_path
from ..mert_cache import load_mert_tape, slice_mert_tape
from ..v01_labels import remap_label_indices
from ..v04_labels import remap_to_v04
from .config import ExperimentConfig


def v10_dataset_kwargs(cfg: ExperimentConfig, storage: str = "mmap") -> dict:
    return {
        "stages": cfg.stages,
        "class_set": cfg.class_set,
        "mel_frames": cfg.mel_frames,
        "storage": storage,
        "audio_tower": cfg.audio_tower,
        "mert_max_frames": cfg.mert_max_frames,
    }


class V10ChartDataset(Dataset):
    """Wraps cached chunks; adds chart_time, beat phase, synthetic bpm."""

    def __init__(
        self,
        song_ids: list[str],
        *,
        stages: tuple[str, ...] = (V01_STAGE,),
        class_set: str = "v01",
        root: Path | None = None,
        mel_frames: int = 64,
        unified_path: Path = UNIFIED_PATH,
        storage: str = "mmap",
        default_bpm: float = 120.0,
        audio_tower: str = "mel",
        mert_max_frames: int = 384,
        require_mert: bool = True,
    ) -> None:
        self.class_set = class_set
        self.default_bpm = default_bpm
        self.audio_tower = audio_tower
        self.mert_max_frames = mert_max_frames
        self.require_mert = require_mert
        self.root = root or Path(__file__).resolve().parents[3]
        self.unified = load_unified_index(unified_path)
        self.base = ChartChunkDataset(
            song_ids,
            stages=stages,
            root=self.root,
            mel_frames=mel_frames,
            unified_path=unified_path,
            storage=storage,  # type: ignore[arg-type]
        )
        self._mert_handles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._mert_missing: set[str] = set()
        if audio_tower == "mert":
            self._index = self._build_mert_index(song_ids)
        else:
            self._index = list(range(len(self.base)))
        self.note_class_weights = self._class_weights()

    def _build_mert_index(self, song_ids: list[str]) -> list[int]:
        """Map dataset indices to base indices with valid MERT cache."""
        present_songs = set(song_ids)
        out: list[int] = []
        missing: set[str] = set()
        for idx in range(len(self.base)):
            sid = self.base.song_id_at(idx)
            if sid not in present_songs:
                continue
            if sid in missing:
                continue
            if sid not in self._mert_handles:
                rec = self.unified.get(sid)
                if rec is None:
                    missing.add(sid)
                    continue
                loaded = load_mert_tape(sid, rec, self.root)
                if loaded is None:
                    missing.add(sid)
                    if self.require_mert:
                        path = mert_cache_path(sid)
                        raise FileNotFoundError(
                            f"MERT cache missing for {sid!r}: {path}\n"
                            "Run: python workspace/warm_mert_cache.py "
                            f"--song-id {sid}"
                        )
                    continue
                self._mert_handles[sid] = loaded
            if sid in self._mert_handles:
                out.append(idx)
        self._mert_missing = missing
        if not out and self.require_mert:
            raise FileNotFoundError(
                "No samples with MERT cache. "
                "Run: python workspace/warm_mert_cache.py --song-id <id>"
            )
        return out

    def _class_weights(self) -> torch.Tensor:
        if self.class_set == "v01":
            from ..v01_labels import accumulate_v01_counts, v01_class_weights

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
        if self.class_set == "v04":
            from ..v04_labels import (
                N_V04_CLASSES,
                compute_v04_note_weights,
                remap_to_v04,
            )

            counts = np.zeros(N_V04_CLASSES, dtype=np.float64)
            if self.base.storage == "mmap":
                seen: set[str] = set()
                for ref in self.base.refs:
                    key = str(ref.cache_path)
                    if key in seen:
                        continue
                    seen.add(key)
                    with np.load(ref.cache_path, mmap_mode="r", allow_pickle=False) as z:
                        flat = remap_to_v04(z["note_labels"].reshape(-1))
                        for c in range(N_V04_CLASSES):
                            counts[c] += float((flat == c).sum())
            else:
                for s in self.base.samples:
                    for lbl in remap_to_v04(s.note_labels):
                        counts[int(lbl)] += 1.0
            return compute_v04_note_weights(counts)
        return self.base.note_class_weights

    def _remap_labels(self, labels: torch.Tensor) -> torch.Tensor:
        arr = labels.numpy()
        if self.class_set == "v01":
            return torch.from_numpy(remap_label_indices(arr))
        if self.class_set == "v04":
            return torch.from_numpy(remap_to_v04(arr))
        return labels

    def _slot_meta(self, chart_times: np.ndarray) -> dict[str, torch.Tensor]:
        n = len(chart_times)
        idx = np.arange(n, dtype=np.int64)
        return {
            "chart_time": torch.from_numpy(chart_times.astype(np.float32)),
            "subdiv_idx": torch.from_numpy((idx % SUBDIV_PER_BEAT).astype(np.int64)),
            "beat_in_measure": torch.from_numpy(
                ((idx // SUBDIV_PER_BEAT) % 4).astype(np.int64)
            ),
            "bpm_local": torch.full((n,), self.default_bpm, dtype=torch.float32),
            "gogo": torch.zeros(n, dtype=torch.float32),
        }

    def _attach_mert(
        self,
        out: dict[str, torch.Tensor],
        song_id: str,
        chart_times: np.ndarray,
    ) -> None:
        tape, audio_times = self._mert_handles[song_id]
        t_start = float(chart_times[0])
        t_end = float(chart_times[-1])
        latent, times, mask = slice_mert_tape(
            tape,
            audio_times,
            t_start,
            t_end,
            max_frames=self.mert_max_frames,
        )
        out["audio_latent"] = torch.from_numpy(latent)
        out["audio_times"] = torch.from_numpy(times)
        out["audio_mask"] = torch.from_numpy(mask)

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        base_idx = self._index[idx]
        item = self.base[base_idx]
        chart_times = self.base.chart_times_at(base_idx)
        meta = self._slot_meta(chart_times)
        out = {
            "mel": item["mel"],
            "position_frac": item["position_frac"],
            "stage": item["stage"],
            "note_labels": self._remap_labels(item["note_labels"]),
            **meta,
        }
        out["gogo"] = item["gogo_labels"].float()
        if self.audio_tower == "mert":
            sid = self.base.song_id_at(base_idx)
            self._attach_mert(out, sid, chart_times)
        return out

    def _base_idx(self, idx: int) -> int:
        return self._index[idx]

    def chart_times_at(self, idx: int) -> np.ndarray:
        return self.base.chart_times_at(self._base_idx(idx))

    def full_note_labels_at(self, idx: int) -> np.ndarray:
        """Unremapped NOTE_CLASSES labels from chunk cache."""
        base_idx = self._base_idx(idx)
        item = self.base[base_idx]
        return item["note_labels"].numpy().astype(np.int64, copy=False)

    def chunk_idx_at(self, idx: int) -> int:
        return self.base.chunk_idx_at(self._base_idx(idx))

    def stage_at(self, idx: int) -> int:
        return self.base.stage_at(self._base_idx(idx))

    def song_id_at(self, idx: int) -> str:
        return self.base.song_id_at(self._base_idx(idx))
