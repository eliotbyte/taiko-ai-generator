"""v0.4 dataset: one song = audio slot memory + event token sequence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import (
    STAGE_TO_IDX,
    V01_STAGE,
    V04_MAX_AUDIO_SLOTS,
    V04_MAX_SEQ_LEN,
    V04_TOK_PAD,
)
from .dataset import UNIFIED_PATH
from .v01_dataset import V01ChartDataset
from .v04_labels import remap_to_v04
from .v04_tokens import labels_to_event_tokens, pad_token_batch


@dataclass(frozen=True)
class SongRecord:
    song_id: str
    cache_path: Path
    rows: list[int]  # npz rows sorted by chunk_idx


class ARSongDataset(Dataset):
    """Normal-only full songs as (slot_features, event_tokens)."""

    def __init__(
        self,
        song_ids: list[str],
        *,
        max_audio_slots: int = V04_MAX_AUDIO_SLOTS,
        max_seq_len: int = V04_MAX_SEQ_LEN,
        root: Path | None = None,
        unified_path: Path = UNIFIED_PATH,
        storage: str = "mmap",
    ) -> None:
        self.max_audio_slots = max_audio_slots
        self.max_seq_len = max_seq_len
        self.base = V01ChartDataset(
            song_ids,
            root=root,
            unified_path=unified_path,
            storage=storage,  # type: ignore[arg-type]
        )
        self.songs = self._build_songs()

    def _build_songs(self) -> list[SongRecord]:
        if self.base.storage != "mmap":
            by_song: dict[str, list[tuple[int, int]]] = {}
            for i, s in enumerate(self.base.samples):
                by_song.setdefault(s.song_id, []).append((s.chunk_idx, i))
            out: list[SongRecord] = []
            for sid, pairs in by_song.items():
                pairs.sort(key=lambda x: x[0])
                out.append(
                    SongRecord(song_id=sid, cache_path=Path("."), rows=[p[1] for p in pairs])
                )
            return out

        chunk_idx_cache: dict[str, np.ndarray] = {}
        path_song: dict[str, str] = {}
        by_path: dict[str, list[tuple[int, int]]] = {}
        for ref in self.base.refs:
            path = str(ref.cache_path)
            path_song[path] = ref.song_id
            if path not in chunk_idx_cache:
                with np.load(ref.cache_path, mmap_mode="r", allow_pickle=False) as z:
                    chunk_idx_cache[path] = np.asarray(z["chunk_idx"])
            cidx = int(chunk_idx_cache[path][ref.row])
            by_path.setdefault(path, []).append((cidx, ref.row))

        songs: list[SongRecord] = []
        for path, pairs in by_path.items():
            pairs.sort(key=lambda x: x[0])
            songs.append(
                SongRecord(
                    song_id=path_song[path],
                    cache_path=Path(path),
                    rows=[p[1] for p in pairs],
                )
            )
        return songs

    def __len__(self) -> int:
        return len(self.songs)

    def _load_song_arrays(self, rec: SongRecord) -> dict[str, np.ndarray]:
        slot_mel_parts: list[np.ndarray] = []
        slot_onset_parts: list[np.ndarray] = []
        label_parts: list[np.ndarray] = []

        if self.base.storage == "mmap":
            z = self.base.base._get_npz(rec.cache_path)
            for row in rec.rows:
                slot_mel_parts.append(np.asarray(z["slot_mel"][row], dtype=np.float32))
                slot_onset_parts.append(np.asarray(z["slot_onset"][row], dtype=np.float32))
                label_parts.append(
                    remap_to_v04(np.asarray(z["note_labels"][row], dtype=np.int64))
                )
        else:
            for row in rec.rows:
                s = self.base.samples[row]
                slot_mel_parts.append(s.slot_mel.astype(np.float32))
                slot_onset_parts.append(s.slot_onset.astype(np.float32))
                label_parts.append(remap_to_v04(s.note_labels))

        return {
            "slot_mel": np.concatenate(slot_mel_parts, axis=0),
            "slot_onset": np.concatenate(slot_onset_parts, axis=0),
            "labels": np.concatenate(label_parts, axis=0),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.songs[idx]
        arr = self._load_song_arrays(rec)
        n = min(arr["labels"].shape[0], self.max_audio_slots)
        tokens = labels_to_event_tokens(arr["labels"][:n], max_seq_len=self.max_seq_len)

        slot_mel = np.zeros((self.max_audio_slots, arr["slot_mel"].shape[1]), dtype=np.float32)
        slot_onset = np.zeros(self.max_audio_slots, dtype=np.float32)
        beat_idx = np.zeros(self.max_audio_slots, dtype=np.float32)
        audio_mask = np.zeros(self.max_audio_slots, dtype=np.float32)

        slot_mel[:n] = arr["slot_mel"][:n]
        slot_onset[:n] = arr["slot_onset"][:n]
        beat_idx[:n] = np.arange(n, dtype=np.float32) / max(n, 1)
        audio_mask[:n] = 1.0

        tok_ids, tok_mask = pad_token_batch([tokens], max_len=self.max_seq_len)
        tok_ids = tok_ids[0]
        tok_mask = tok_mask[0]

        # Teacher forcing: predict token[t+1] from prefix token[:t+1]
        token_in = np.full(self.max_seq_len, V04_TOK_PAD, dtype=np.int64)
        token_out = np.full(self.max_seq_len, V04_TOK_PAD, dtype=np.int64)
        loss_mask = np.zeros(self.max_seq_len, dtype=np.float32)
        seq_n = int(tok_mask.sum())
        if seq_n > 1:
            token_in[: seq_n - 1] = tok_ids[: seq_n - 1]
            token_out[: seq_n - 1] = tok_ids[1:seq_n]
            loss_mask[: seq_n - 1] = 1.0

        return {
            "token_in": torch.from_numpy(token_in),
            "token_out": torch.from_numpy(token_out),
            "token_loss_mask": torch.from_numpy(loss_mask),
            "slot_mel": torch.from_numpy(slot_mel),
            "slot_onset": torch.from_numpy(slot_onset),
            "slot_beat_idx": torch.from_numpy(beat_idx),
            "audio_mask": torch.from_numpy(audio_mask),
            "stage": torch.tensor(STAGE_TO_IDX[V01_STAGE], dtype=torch.long),
            "n_slots": torch.tensor(n, dtype=torch.long),
        }

    def song_id_at(self, idx: int) -> str:
        return self.songs[idx].song_id
