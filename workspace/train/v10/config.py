"""Experiment configuration for v10 ablations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path
from typing import Literal


AudioTower = Literal["mel", "mert"]
ClassSet = Literal["v01", "v04", "full"]


@dataclass
class ExperimentConfig:
    # E1
    audio_tower: AudioTower = "mel"
    # E2
    time_bias: bool = False
    time_bias_lambda: float = 10.0
    # E3 / E4
    n_decoder_layers: int = 4
    n_cross_layers: int = 1  # 1 = only first layer; 4 = every layer
    # E5
    class_set: ClassSet = "v01"
    # E6
    stages: tuple[str, ...] = ("Normal",)
    # model
    d_model: int = 256
    n_heads: int = 4
    dropout: float = 0.1
    n_mels: int = 80
    mel_frames: int = 64
    mert_dim: int = 768
    mert_max_frames: int = 384
    # train
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 50
    amp: bool = True
    # loss (M5 weights)
    rest_floor_ratio: float = 2.0
    sustain_scale: float = 0.25
    # presence aux + roll grammar (v10 recovery)
    presence_weight: float = 0.5
    bigram_weight: float = 0.1
    presence_threshold: float = 0.25
    ka_boost: float = 1.5
    don_boost: float = 1.5
    hit_ce_weight: float = 0.0
    density_weight: float = 1.5
    gap_weight: float = 1.25
    # paths
    out_dir: Path = field(default_factory=lambda: Path("workspace/train/outputs/v10"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        d["stages"] = list(self.stages)
        d["out_dir"] = str(self.out_dir)
        path.write_text(json.dumps(d, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        d = json.loads(path.read_text(encoding="utf-8"))
        d["stages"] = tuple(d["stages"])
        d["out_dir"] = Path(d["out_dir"])
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        return cls(**d)
