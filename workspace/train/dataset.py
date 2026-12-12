"""M1 dataset: one song, 8-beat chunks, GT grid labels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from chart_parser import BpmSegment

from .constants import (
    DEFAULT_SONG_ID,
    N_NOTE_CLASSES,
    NOTE_CLASSES,
    NOTE_TO_IDX,
    PRIOR_STAGE,
    SLOTS_PER_CHUNK,
    STAGE_TO_IDX,
    STAGES,
    SUBDIV_PER_BEAT,
)
from .chunk_cache import (
    accumulate_label_counts,
    cache_path,
    cached_chunk_count,
    load_cached,
    needs_mmap_repack,
    save_cached,
)
from .context import ContextIndex
from .weights import compute_note_class_weights
from .features import (
    compute_mel_and_onset,
    extract_chunk_mel,
    load_padded_audio,
    sample_at_time,
)
from .grid import build_snap_grid, iter_chunks, load_bpm_timeline

_ROOT = Path(__file__).resolve().parents[2]
UNIFIED_PATH = _ROOT / "workspace" / "data" / "unified.jsonl"


def load_unified_record(song_id: str, path: Path = UNIFIED_PATH) -> dict:
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["id"] == song_id:
                return rec
    raise KeyError(f"song id not in unified.jsonl: {song_id!r}")


@dataclass
class ChunkSample:
    song_id: str
    chunk_idx: int
    chart_beat_start: int
    chart_times: np.ndarray
    mel: np.ndarray
    slot_mel: np.ndarray
    slot_onset: np.ndarray
    slot_beat_idx: np.ndarray
    position_frac: float
    style_vec: np.ndarray
    section_id: int
    stage: int
    condition_mask: np.ndarray
    condition_types: np.ndarray
    note_labels: np.ndarray
    gogo_labels: np.ndarray
    scroll_labels: np.ndarray


@dataclass(frozen=True)
class ChunkRef:
    song_id: str
    cache_path: Path
    row: int
    stage: int


def _tensors_from_npz_row(z: np.lib.npyio.NpzFile, row: int) -> dict[str, torch.Tensor]:
    mel = z["mel"]
    slot_mel = z["slot_mel"]
    return {
        "mel": torch.from_numpy(np.asarray(mel[row], dtype=np.float32)),
        "slot_mel": torch.from_numpy(np.asarray(slot_mel[row], dtype=np.float32)),
        "slot_onset": torch.from_numpy(np.asarray(z["slot_onset"][row], dtype=np.float32)),
        "slot_beat_idx": torch.from_numpy(np.asarray(z["slot_beat_idx"][row], dtype=np.float32)),
        "position_frac": torch.tensor(float(z["position_frac"][row]), dtype=torch.float32),
        "style_vec": torch.from_numpy(np.asarray(z["style_vec"][row], dtype=np.float32)),
        "section_id": torch.tensor(int(z["section_id"][row]), dtype=torch.long),
        "stage": torch.tensor(int(z["stage"][row]), dtype=torch.long),
        "condition_mask": torch.from_numpy(np.asarray(z["condition_mask"][row], dtype=np.float32)),
        "condition_types": torch.from_numpy(np.asarray(z["condition_types"][row], dtype=np.int64)),
        "note_labels": torch.from_numpy(np.asarray(z["note_labels"][row], dtype=np.int64)),
        "gogo_labels": torch.from_numpy(np.asarray(z["gogo_labels"][row], dtype=np.int64)),
        "scroll_labels": torch.from_numpy(np.asarray(z["scroll_labels"][row], dtype=np.int64)),
    }


def _condition_from_grid(slots: list) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
    ctypes = np.zeros(SLOTS_PER_CHUNK, dtype=np.int64)
    for i, slot in enumerate(slots):
        if slot.note_idx != NOTE_TO_IDX["REST"]:
            mask[i] = 1.0
            ctypes[i] = slot.note_idx
    return mask, ctypes


def build_song_chunk_samples(
    rec: dict,
    root: Path,
    *,
    stages: tuple[str, ...] = STAGES,
    mel_frames: int = 64,
    ctx: ContextIndex | None = None,
) -> list[ChunkSample]:
    ctx = ctx or ContextIndex()
    song_id = rec["id"]
    tja = root / rec["tja_path"].replace("\\", "/")
    audio = root / rec["audio_path"].replace("\\", "/")
    offset = float(rec["offset"])
    duration = float(rec["duration_sec"])

    segments = load_bpm_timeline(tja)
    if not segments:
        segments = [BpmSegment(start_sec=-offset, bpm=float(rec["bpm"]))]

    grids: dict[str, list] = {}
    for stage in stages:
        grids[stage] = build_snap_grid(
            rec["difficulties"][stage]["events"],
            segments,
            offset_sec=offset,
            duration_sec=duration,
        )

    base_grid = grids[stages[0]]
    chunks = iter_chunks(base_grid, duration_sec=duration)
    if not chunks:
        return []

    y, sr = load_padded_audio(audio, offset)
    mel, mel_times, oenv, oenv_times = compute_mel_and_onset(y, sr)

    samples: list[ChunkSample] = []
    for ch in chunks:
        s = ch.beat_start * SUBDIV_PER_BEAT
        e = s + SLOTS_PER_CHUNK
        if e > len(base_grid):
            continue

        pad_end = ch.padded_t_end + (60.0 / float(rec["bpm"]))
        chunk_mel = extract_chunk_mel(mel, mel_times, ch.padded_t_start, pad_end)
        if chunk_mel.shape[0] < mel_frames:
            pad = np.zeros(
                (mel_frames - chunk_mel.shape[0], chunk_mel.shape[1]),
                dtype=np.float32,
            )
            chunk_mel = np.concatenate([chunk_mel, pad], axis=0)
        else:
            chunk_mel = chunk_mel[:mel_frames]

        slot_mel = np.zeros((SLOTS_PER_CHUNK, mel.shape[0]), dtype=np.float32)
        slot_onset = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
        chart_times = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
        for si, slot in enumerate(ch.slots):
            sm, so = sample_at_time(
                mel, mel_times, oenv, oenv_times, slot.padded_time
            )
            slot_mel[si] = sm
            slot_onset[si] = so
            chart_times[si] = slot.chart_time

        beat_idx = np.arange(SLOTS_PER_CHUNK, dtype=np.float32) / SLOTS_PER_CHUNK
        style, section_id = ctx.for_chunk(song_id, ch.beat_start)

        for stage in stages:
            stage_slots = grids[stage][s:e]
            if len(stage_slots) != SLOTS_PER_CHUNK:
                continue
            note_labels = np.array([sl.note_idx for sl in stage_slots], dtype=np.int64)
            gogo_labels = np.array([sl.gogo for sl in stage_slots], dtype=np.int64)
            scroll_labels = np.array(
                [sl.scroll_bucket for sl in stage_slots], dtype=np.int64
            )

            prior = PRIOR_STAGE[stage]
            if prior is None or prior not in grids:
                cond_mask = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
                cond_types = np.zeros(SLOTS_PER_CHUNK, dtype=np.int64)
            else:
                cond_mask, cond_types = _condition_from_grid(grids[prior][s:e])

            samples.append(
                ChunkSample(
                    song_id=song_id,
                    chunk_idx=ch.chunk_idx,
                    chart_beat_start=ch.beat_start,
                    chart_times=chart_times,
                    mel=chunk_mel,
                    slot_mel=slot_mel,
                    slot_onset=slot_onset,
                    slot_beat_idx=beat_idx,
                    position_frac=ch.position_frac,
                    style_vec=np.array(style, dtype=np.float32),
                    section_id=section_id,
                    stage=STAGE_TO_IDX[stage],
                    condition_mask=cond_mask,
                    condition_types=cond_types,
                    note_labels=note_labels,
                    gogo_labels=gogo_labels,
                    scroll_labels=scroll_labels,
                )
            )
    return samples


class ChartChunkDataset(Dataset):
    """Multi-song 8-beat chunks with cascade stages (M2+).

    storage='mmap' keeps only index + mmap npz per worker (~GB not ~20GB×workers).
    storage='ram' loads all ChunkSample objects,
    """

    def __init__(
        self,
        song_ids: list[str],
        *,
        stages: tuple[str, ...] = STAGES,
        root: Path | None = None,
        mel_frames: int = 64,
        unified_path: Path = UNIFIED_PATH,
        use_cache: bool = True,
        storage: Literal["ram", "mmap"] = "mmap",
    ) -> None:
        self.root = root or _ROOT
        self.song_ids = list(song_ids)
        self.stages = stages
        self.mel_frames = mel_frames
        self.use_cache = use_cache
        self.storage = storage
        self.unified = load_unified_index(unified_path)
        self.ctx = ContextIndex()

        self.samples: list[ChunkSample] = []
        self.refs: list[ChunkRef] = []
        self._npz_handles: dict[str, np.lib.npyio.NpzFile] = {}
        self._needs_uncompressed = storage == "mmap"

        n_ids = len(self.song_ids)
        n_hit = 0
        n_miss = 0
        for i, sid in enumerate(self.song_ids):
            if n_ids >= 20 and i % 100 == 0:
                print(
                    f"  dataset [{i}/{n_ids}] cache hit={n_hit} miss={n_miss}",
                    flush=True,
                )
            rec = self.unified.get(sid)
            if rec is None:
                continue
            song_samples: list[ChunkSample] | None = None
            if self.use_cache:
                song_samples = load_cached(
                    sid, rec, self.root, stages=stages, mel_frames=mel_frames
                )
            if song_samples is None:
                song_samples = build_song_chunk_samples(
                    rec,
                    self.root,
                    stages=stages,
                    mel_frames=mel_frames,
                    ctx=self.ctx,
                )
                if self.use_cache and song_samples:
                    save_cached(
                        sid,
                        rec,
                        self.root,
                        song_samples,
                        stages=stages,
                        mel_frames=mel_frames,
                    )
                n_miss += 1
            else:
                n_hit += 1
                if self._needs_uncompressed and song_samples:
                    path = cache_path(sid, stages, mel_frames)
                    if needs_mmap_repack(path):
                        save_cached(
                            sid,
                            rec,
                            self.root,
                            song_samples,
                            stages=stages,
                            mel_frames=mel_frames,
                        )

            if not song_samples:
                continue
            if storage == "ram":
                self.samples.extend(song_samples)
            else:
                path = cache_path(sid, stages, mel_frames)
                n = cached_chunk_count(path)
                with np.load(path, mmap_mode="r", allow_pickle=False) as z:
                    stages_arr = z["stage"]
                    for row in range(n):
                        self.refs.append(
                            ChunkRef(
                                song_id=sid,
                                cache_path=path,
                                row=row,
                                stage=int(stages_arr[row]),
                            )
                        )
        if n_ids >= 20:
            n_chunks = len(self.refs) if storage == "mmap" else len(self.samples)
            print(
                f"  dataset done cache hit={n_hit} miss={n_miss} "
                f"chunks={n_chunks} storage={storage}",
                flush=True,
            )
        self.note_class_weights = self._class_weights()

    def _get_npz(self, path: Path) -> np.lib.npyio.NpzFile:
        key = str(path)
        handle = self._npz_handles.get(key)
        if handle is None:
            handle = np.load(path, mmap_mode="r", allow_pickle=False)
            self._npz_handles[key] = handle
        return handle

    def chart_times_at(self, idx: int) -> np.ndarray:
        if self.storage == "ram":
            return self.samples[idx].chart_times
        ref = self.refs[idx]
        z = self._get_npz(ref.cache_path)
        return np.asarray(z["chart_times"][ref.row], dtype=np.float32)

    def chunk_idx_at(self, idx: int) -> int:
        if self.storage == "ram":
            return self.samples[idx].chunk_idx
        ref = self.refs[idx]
        z = self._get_npz(ref.cache_path)
        return int(z["chunk_idx"][ref.row])

    def song_id_at(self, idx: int) -> str:
        if self.storage == "ram":
            return self.samples[idx].song_id
        return self.refs[idx].song_id

    def stage_at(self, idx: int) -> int:
        if self.storage == "ram":
            return self.samples[idx].stage
        return self.refs[idx].stage

    def _class_weights(self) -> torch.Tensor:
        counts = np.zeros(N_NOTE_CLASSES, dtype=np.float64)
        if self.storage == "ram":
            for s in self.samples:
                for lbl in s.note_labels:
                    counts[lbl] += 1.0
        else:
            seen: set[str] = set()
            for ref in self.refs:
                key = str(ref.cache_path)
                if key in seen:
                    continue
                seen.add(key)
                accumulate_label_counts(ref.cache_path, counts)
        return compute_note_class_weights(counts)

    def __len__(self) -> int:
        return len(self.refs) if self.storage == "mmap" else len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.storage == "ram":
            s = self.samples[idx]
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
        ref = self.refs[idx]
        z = self._get_npz(ref.cache_path)
        return _tensors_from_npz_row(z, ref.row)


def load_unified_index(path: Path = UNIFIED_PATH) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


@dataclass
class SongSample:
    chunk_idx: int
    mel: np.ndarray
    slot_mel: np.ndarray
    slot_onset: np.ndarray
    slot_beat_idx: np.ndarray
    position_frac: float
    note_labels: np.ndarray
    gogo_labels: np.ndarray
    scroll_labels: np.ndarray


class M1SongDataset(Dataset):
    """All 8-beat chunks from one song (Easy difficulty)."""

    def __init__(
        self,
        song_id: str = DEFAULT_SONG_ID,
        *,
        difficulty: str = "Easy",
        root: Path | None = None,
        mel_frames: int = 64,
    ) -> None:
        self.root = root or _ROOT
        self.song_id = song_id
        self.difficulty = difficulty
        self.mel_frames = mel_frames

        rec = load_unified_record(song_id)
        self.record = rec
        tja = self.root / rec["tja_path"].replace("\\", "/")
        audio = self.root / rec["audio_path"].replace("\\", "/")
        offset = float(rec["offset"])
        duration = float(rec["duration_sec"])

        segments = load_bpm_timeline(tja)
        if not segments:
            segments = [BpmSegment(start_sec=-offset, bpm=float(rec["bpm"]))]
        grid = build_snap_grid(
            rec["difficulties"][difficulty]["events"],
            segments,
            offset_sec=offset,
            duration_sec=duration,
        )
        self.all_slots = grid
        self.chunks = iter_chunks(grid, duration_sec=duration)

        y, sr = load_padded_audio(audio, offset)
        mel, mel_times, oenv, oenv_times = compute_mel_and_onset(y, sr)

        self.samples: list[SongSample] = []
        for ch in self.chunks:
            pad_end = ch.padded_t_end + (60.0 / float(rec["bpm"]))
            chunk_mel = extract_chunk_mel(mel, mel_times, ch.padded_t_start, pad_end)
            if chunk_mel.shape[0] < self.mel_frames:
                pad = np.zeros(
                    (self.mel_frames - chunk_mel.shape[0], chunk_mel.shape[1]),
                    dtype=np.float32,
                )
                chunk_mel = np.concatenate([chunk_mel, pad], axis=0)
            else:
                chunk_mel = chunk_mel[: self.mel_frames]

            slot_mel = np.zeros((SLOTS_PER_CHUNK, mel.shape[0]), dtype=np.float32)
            slot_onset = np.zeros(SLOTS_PER_CHUNK, dtype=np.float32)
            note_labels = np.zeros(SLOTS_PER_CHUNK, dtype=np.int64)
            gogo_labels = np.zeros(SLOTS_PER_CHUNK, dtype=np.int64)
            scroll_labels = np.zeros(SLOTS_PER_CHUNK, dtype=np.int64)

            for si, slot in enumerate(ch.slots):
                sm, so = sample_at_time(
                    mel, mel_times, oenv, oenv_times, slot.padded_time
                )
                slot_mel[si] = sm
                slot_onset[si] = so
                note_labels[si] = slot.note_idx
                gogo_labels[si] = slot.gogo
                scroll_labels[si] = slot.scroll_bucket

            beat_idx = np.arange(SLOTS_PER_CHUNK, dtype=np.float32) / SLOTS_PER_CHUNK
            self.samples.append(
                SongSample(
                    chunk_idx=ch.chunk_idx,
                    mel=chunk_mel,
                    slot_mel=slot_mel,
                    slot_onset=slot_onset,
                    slot_beat_idx=beat_idx,
                    position_frac=ch.position_frac,
                    note_labels=note_labels,
                    gogo_labels=gogo_labels,
                    scroll_labels=scroll_labels,
                )
            )

        self.note_class_weights = self._class_weights()

    def _class_weights(self) -> torch.Tensor:
        counts = np.zeros(N_NOTE_CLASSES, dtype=np.float64)
        for s in self.samples:
            for lbl in s.note_labels:
                counts[lbl] += 1.0
        return compute_note_class_weights(counts)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {
            "mel": torch.from_numpy(s.mel),
            "slot_mel": torch.from_numpy(s.slot_mel),
            "slot_onset": torch.from_numpy(s.slot_onset),
            "slot_beat_idx": torch.from_numpy(s.slot_beat_idx),
            "position_frac": torch.tensor(s.position_frac, dtype=torch.float32),
            "note_labels": torch.from_numpy(s.note_labels),
            "gogo_labels": torch.from_numpy(s.gogo_labels),
            "scroll_labels": torch.from_numpy(s.scroll_labels),
        }

    def label_summary(self) -> str:
        counts = {name: 0 for name in NOTE_CLASSES}
        for s in self.samples:
            for lbl in s.note_labels:
                counts[NOTE_CLASSES[int(lbl)]] += 1
        parts = [f"{k}={v}" for k, v in counts.items() if v > 0]
        return ", ".join(parts)
