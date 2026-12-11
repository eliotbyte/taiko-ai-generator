"""v0.5 dataset: full-song DON/KA tokens + difficulty scalar conditioning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import NOTE_TO_IDX, STAGE_TO_IDX, V01_STAGE, V04_MAX_AUDIO_SLOTS, V04_MAX_SEQ_LEN
from .dataset import ChartChunkDataset, UNIFIED_PATH
from .v01_labels import remap_label_indices
from .v05_tokens import V05_TOK_PAD, donka_labels_to_event_tokens, pad_token_batch


SUSTAIN_CHUNK_NOTE_IDX = frozenset(
    {
        NOTE_TO_IDX["ROLL_START"],
        NOTE_TO_IDX["ROLL_BIG_START"],
        NOTE_TO_IDX["BALLOON_START"],
        NOTE_TO_IDX["BALLOON_BIG_START"],
        NOTE_TO_IDX["ROLL_END"],
    }
)


@dataclass(frozen=True)
class SongRecord:
    song_id: str
    cache_path: Path
    rows: list[int]  # npz rows sorted by chunk_idx (and filtered)


def load_difficulty_scores(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    songs = data.get("songs") or {}
    out: dict[str, float] = {}
    for sid, rec in songs.items():
        try:
            out[str(sid)] = float(rec.get("difficulty_score", 0.5))
        except (TypeError, ValueError):
            out[str(sid)] = 0.5
    return out


class V05DonKaARSongDataset(Dataset):
    """Normal full songs, DON/KA-only event tokens, plus difficulty scalar."""

    def __init__(
        self,
        song_ids: list[str],
        *,
        max_audio_slots: int = V04_MAX_AUDIO_SLOTS,
        max_seq_len: int = V04_MAX_SEQ_LEN,
        root: Path | None = None,
        unified_path: Path = UNIFIED_PATH,
        storage: str = "mmap",
        difficulty_path: Path | None = None,
        exclude_sustain_chunks: bool = True,
    ) -> None:
        self.max_audio_slots = max_audio_slots
        self.max_seq_len = max_seq_len
        self.exclude_sustain_chunks = exclude_sustain_chunks

        self.base = ChartChunkDataset(
            song_ids,
            stages=(V01_STAGE,),
            root=root,
            unified_path=unified_path,
            storage=storage,  # type: ignore[arg-type]
        )
        self.songs = self._build_songs()

        self.difficulty = (
            load_difficulty_scores(difficulty_path)
            if difficulty_path is not None
            else {}
        )

    def _build_songs(self) -> list[SongRecord]:
        if self.base.storage != "mmap":
            by_song: dict[str, list[tuple[int, int]]] = {}
            for i, s in enumerate(self.base.samples):
                if self.exclude_sustain_chunks and any(
                    int(lbl) in SUSTAIN_CHUNK_NOTE_IDX for lbl in s.note_labels
                ):
                    continue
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
            keep_rows: list[int] = []
            if self.exclude_sustain_chunks:
                with np.load(Path(path), mmap_mode="r", allow_pickle=False) as z:
                    lbl = z["note_labels"]
                    for _, row in pairs:
                        if np.isin(
                            np.asarray(lbl[row], dtype=np.int64),
                            list(SUSTAIN_CHUNK_NOTE_IDX),
                        ).any():
                            continue
                        keep_rows.append(row)
            else:
                keep_rows = [p[1] for p in pairs]
            if keep_rows:
                songs.append(
                    SongRecord(
                        song_id=path_song[path],
                        cache_path=Path(path),
                        rows=keep_rows,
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
            z = self.base._get_npz(rec.cache_path)
            for row in rec.rows:
                slot_mel_parts.append(np.asarray(z["slot_mel"][row], dtype=np.float32))
                slot_onset_parts.append(np.asarray(z["slot_onset"][row], dtype=np.float32))
                label_parts.append(np.asarray(z["note_labels"][row], dtype=np.int64))
        else:
            for row in rec.rows:
                s = self.base.samples[row]
                slot_mel_parts.append(s.slot_mel.astype(np.float32))
                slot_onset_parts.append(s.slot_onset.astype(np.float32))
                label_parts.append(s.note_labels.astype(np.int64))

        return {
            "slot_mel": np.concatenate(slot_mel_parts, axis=0),
            "slot_onset": np.concatenate(slot_onset_parts, axis=0),
            "full_labels": np.concatenate(label_parts, axis=0),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.songs[idx]
        arr = self._load_song_arrays(rec)

        full = arr["full_labels"]
        v01 = remap_label_indices(full)  # 0=REST, 1=DON, 2=KA

        n = min(v01.shape[0], self.max_audio_slots)
        tokens = donka_labels_to_event_tokens(v01[:n], max_seq_len=self.max_seq_len)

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

        token_in = np.full(self.max_seq_len, V05_TOK_PAD, dtype=np.int64)
        token_out = np.full(self.max_seq_len, V05_TOK_PAD, dtype=np.int64)
        loss_mask = np.zeros(self.max_seq_len, dtype=np.float32)
        seq_n = int(tok_mask.sum())
        if seq_n > 1:
            token_in[: seq_n - 1] = tok_ids[: seq_n - 1]
            token_out[: seq_n - 1] = tok_ids[1:seq_n]
            loss_mask[: seq_n - 1] = 1.0

        diff = float(self.difficulty.get(rec.song_id, 0.5))

        return {
            "token_in": torch.from_numpy(token_in),
            "token_out": torch.from_numpy(token_out),
            "token_loss_mask": torch.from_numpy(loss_mask),
            "slot_mel": torch.from_numpy(slot_mel),
            "slot_onset": torch.from_numpy(slot_onset),
            "slot_beat_idx": torch.from_numpy(beat_idx),
            "audio_mask": torch.from_numpy(audio_mask),
            "difficulty": torch.tensor(diff, dtype=torch.float32),
            "stage": torch.tensor(STAGE_TO_IDX[V01_STAGE], dtype=torch.long),
            "n_slots": torch.tensor(n, dtype=torch.long),
        }

    def song_id_at(self, idx: int) -> str:
        return self.songs[idx].song_id

