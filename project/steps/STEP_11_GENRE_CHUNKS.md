# STEP_11 — Dynamic audio style / genre chunks

**Status:** in progress  
**Script:** `workspace/build_genre_chunks.py`  
**Output:** `workspace/data/genre_chunks.jsonl`

## Backend: Essentia MSD MusiCNN

Same model family as **Essentia.js** browser RT demos (MTG/U PF).

- **Not** PANNs AudioSet (dropped — useless "Music" top tag)
- Tags: `rock`, `pop`, `electronic`, `female vocalists`, `anime`, … (50 MSD / Last.fm style)
- Python: `essentia-tensorflow` (Linux/Docker; no Windows pip wheel)

## Method

1. Load song @ 16 kHz mono.
2. `TensorflowPredictMusiCNN` → framewise tag activations (~1 s hop).
3. Split into **8-beat chart chunks** (GT offset + BPM).
4. Per chunk: mean-pool frames → **top-3** + **top-32** tags.

## Run

```bash
# Docker (recommended on Windows)
docker compose build genre-chunks
docker compose run --rm genre-chunks python workspace/build_genre_chunks.py --limit 10
docker compose run --rm genre-chunks python workspace/build_genre_chunks.py --resume

# Linux with essentia-tensorflow pip
python workspace/build_genre_chunks.py --resume
```

`--resume` only skips songs already tagged with `essentia_msd_musicnn` backend.

## Schema v2

```json
{
  "backend": "essentia_msd_musicnn",
  "chunks": [{"top3": [{"label": "pop", "score": 0.31}, ...], "style_top32": [...]}]
}
```
