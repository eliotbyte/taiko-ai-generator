"""Dataset: mel (conditioning) + mask + chart (target) + prompt.

Strip slices are already 1024×128 (W×H) — no resize.

Supports:
  - strip slices: ``target/*.png`` + matching conditioning/mask + ``target/*.txt``
  - legacy: ``metadata.jsonl``
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _to_tensor_norm() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


class TaikoInpaintDataset(Dataset):
    """Returns tensors in [-1, 1] for images; mask in {0,1} with 1 = inpaint.

    Expected geometry (strip dataset): width=1024, height=128 — loaded as-is.
    """

    def __init__(
        self,
        data_dir: str | Path,
        *,
        height: int = 128,
        width: int = 1024,
        strict_size: bool = True,
    ) -> None:
        self.root = Path(data_dir)
        self.height = int(height)
        self.width = int(width)
        self.strict_size = strict_size
        self.rows: list[dict] = []

        meta_path = self.root / "metadata.jsonl"
        if meta_path.is_file():
            self._load_metadata_jsonl(meta_path)
        else:
            self._load_target_dir()

        if not self.rows:
            raise RuntimeError(f"no valid samples under {self.root}")

        self.tf_rgb = _to_tensor_norm()
        self.tf_mask = transforms.ToTensor()

    def _load_metadata_jsonl(self, meta_path: Path) -> None:
        with meta_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                cond = self.root / row["conditioning"]
                mask = self.root / row["mask"]
                target = self.root / row["target"]
                if cond.is_file() and mask.is_file() and target.is_file():
                    self.rows.append(row)

    def _load_target_dir(self) -> None:
        tgt = self.root / "target"
        cond_dir = self.root / "conditioning"
        mask_dir = self.root / "mask"
        if not tgt.is_dir():
            raise FileNotFoundError(tgt)
        for png in sorted(tgt.glob("*.png")):
            uid = png.stem
            cond = cond_dir / f"{uid}.png"
            mask = mask_dir / f"{uid}.png"
            txt = tgt / f"{uid}.txt"
            if not cond.is_file() or not mask.is_file():
                continue
            self.rows.append(
                {
                    "uuid": uid,
                    "conditioning": f"conditioning/{uid}.png",
                    "mask": f"mask/{uid}.png",
                    "target": f"target/{uid}.png",
                    "prompt_file": f"target/{uid}.txt" if txt.is_file() else "",
                }
            )

    def __len__(self) -> int:
        return len(self.rows)

    def _check_size(self, im: Image.Image, path: Path) -> None:
        w, h = im.size  # PIL: (width, height)
        if w != self.width or h != self.height:
            raise ValueError(
                f"bad size {w}x{h} (WxH) for {path}; expected {self.width}x{self.height}"
            )

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        cond_path = self.root / row["conditioning"]
        tgt_path = self.root / row["target"]
        mask_path = self.root / row["mask"]

        conditioning = Image.open(cond_path).convert("RGB")
        target = Image.open(tgt_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.strict_size:
            self._check_size(conditioning, cond_path)
            self._check_size(target, tgt_path)
            self._check_size(mask, mask_path)

        mask_t = self.tf_mask(mask)
        mask_t = (mask_t > 0.5).float()

        prompt = (row.get("prompt") or "").strip()
        if not prompt and row.get("prompt_file"):
            pf = self.root / row["prompt_file"]
            if pf.is_file():
                prompt = pf.read_text(encoding="utf-8").strip()
        if not prompt:
            prompt = "taiko chart"

        return {
            "conditioning": self.tf_rgb(conditioning),
            "target": self.tf_rgb(target),
            "mask": mask_t,
            "prompt": prompt,
            "uuid": row.get("uuid") or row.get("slug") or str(idx),
        }


def collate_fn(batch: list[dict]) -> dict:
    return {
        "conditioning": torch.stack([b["conditioning"] for b in batch]),
        "target": torch.stack([b["target"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "prompt": [b["prompt"] for b in batch],
        "uuid": [b["uuid"] for b in batch],
    }
