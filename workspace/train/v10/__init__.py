"""v10: non-AR slot classifier (DETR-style) + experiment config."""

from .config import ExperimentConfig
from .model import TaikoSlotModelV10

__all__ = ["ExperimentConfig", "TaikoSlotModelV10"]
