"""Load per-chunk genre + section context (M2)."""

from __future__ import annotations

import json
from pathlib import Path

from preprocess.section_energy import SECTION_TO_ID

_ROOT = Path(__file__).resolve().parents[2]
GENRE_PATH = _ROOT / "workspace" / "data" / "genre_chunks.jsonl"
SECTION_PATH = _ROOT / "workspace" / "data" / "section_chunks.jsonl"
STYLE_DIM = 32


class ContextIndex:
    def __init__(
        self,
        genre_path: Path = GENRE_PATH,
        section_path: Path = SECTION_PATH,
    ) -> None:
        self.genre: dict[str, dict] = {}
        self.section: dict[str, dict] = {}
        if genre_path.is_file():
            with genre_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.genre[row["id"]] = row
        if section_path.is_file():
            with section_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.section[row["id"]] = row

    def for_chunk(
        self, song_id: str, chart_beat_start: int
    ) -> tuple[list[float], int]:
        style = [0.0] * STYLE_DIM
        section_id = SECTION_TO_ID.get("other", 6)

        genre_row = self.genre.get(song_id)
        if genre_row:
            for ch in genre_row.get("chunks", []):
                if ch.get("chart_beat_start") == chart_beat_start:
                    scores = [float(x["score"]) for x in ch.get("style_top32", [])]
                    style[: len(scores)] = scores[:STYLE_DIM]
                    break

        sec_row = self.section.get(song_id)
        if sec_row:
            for ch in sec_row.get("chunks", []):
                if ch.get("chart_beat_start") == chart_beat_start:
                    section_id = int(ch.get("section_id", section_id))
                    break

        return style, section_id
