"""Full-song Normal event examples built from the existing v0.4 cache reader."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .v04_dataset import ARSongDataset
from .v09_tokens import V09_TOK_PAD, labels_to_event_tokens


class V09SongDataset(Dataset):
    def __init__(self, song_ids, *, storage="mmap", max_seq_len=1024):
        self.base = ARSongDataset(song_ids, storage=storage)
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.base)

    def song_id_at(self, index: int) -> str:
        return self.base.song_id_at(index)

    def _chart_times(self, rec, n: int) -> np.ndarray:
        if self.base.base.storage == "mmap":
            z = self.base.base.base._get_npz(rec.cache_path)
            times = np.concatenate(
                [np.asarray(z["chart_times"][row], dtype=np.float32) for row in rec.rows]
            )[:n]
            return times
        return np.arange(n, dtype=np.float32) * 0.125

    def _bpm_from_times(self, times: np.ndarray, pad_to: int) -> np.ndarray:
        n = len(times)
        if n == 0:
            return np.zeros(pad_to, dtype=np.float32)
        if n == 1:
            dt = np.array([0.125], dtype=np.float32)
        else:
            dt = np.diff(times, append=times[-1] + (times[-1] - times[-2]))
        bpm = np.clip(60.0 / (np.maximum(dt, 0.01) * 4.0) / 300.0, 0.1, 1.0).astype(
            np.float32
        )
        if pad_to > n:
            bpm = np.pad(bpm, (0, pad_to - n))
        return bpm

    def __getitem__(self, index):
        old = self.base[index]
        n = int(old["n_slots"])
        labels = np.zeros(n, dtype=np.int64)
        # v04 tokens decode to full labels; map existing type tokens through v01 semantics.
        from .v04_labels import V04_TO_FULL
        from .v04_tokens import event_tokens_to_labels

        full = V04_TO_FULL[event_tokens_to_labels(old["token_in"].numpy(), n)]
        labels[(full == 1) | (full == 3) | (full == 11)] = 1
        labels[(full == 2) | (full == 4) | (full == 12)] = 2
        seq = labels_to_event_tokens(labels, max_seq_len=self.max_seq_len)
        inp = np.full(self.max_seq_len, V09_TOK_PAD)
        out = inp.copy()
        mask = np.zeros(self.max_seq_len, np.float32)
        k = min(len(seq) - 1, self.max_seq_len)
        inp[:k] = seq[:k]
        out[:k] = seq[1 : k + 1]
        mask[:k] = 1
        rec = self.base.songs[index]
        times = self._chart_times(rec, n)
        bpm = self._bpm_from_times(times, len(old["audio_mask"]))
        return {
            "token_in": torch.from_numpy(inp),
            "token_out": torch.from_numpy(out),
            "token_mask": torch.from_numpy(mask),
            "slot_mel": old["slot_mel"],
            "slot_onset": old["slot_onset"],
            "slot_bpm": torch.from_numpy(bpm),
            "audio_mask": old["audio_mask"],
            "n_slots": torch.tensor(n, dtype=torch.long),
        }

    def load_eval_example(self, index: int) -> dict:
        item = self[index]
        rec = self.base.songs[index]
        n = int(item["n_slots"])
        times = self._chart_times(rec, n)
        return {
            "song_id": rec.song_id,
            "n_slots": n,
            "chart_times": times,
            "slot_mel": item["slot_mel"],
            "slot_onset": item["slot_onset"],
            "slot_bpm": item["slot_bpm"],
            "audio_mask": item["audio_mask"],
        }


def collate_v09(batch):
    keys = (
        "token_in",
        "token_out",
        "token_mask",
        "slot_mel",
        "slot_onset",
        "slot_bpm",
        "audio_mask",
    )
    return {k: torch.stack([x[k] for x in batch]) for k in keys}
