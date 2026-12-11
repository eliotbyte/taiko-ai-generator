# STEP_12 — Section chunks (energy heuristic)

**Status:** ready (run after genre merge)  
**Script:** `workspace/build_section_chunks.py`  
**Output:** `workspace/data/section_chunks.jsonl`

## Method

Same **8-beat chunk grid** as `genre_chunks.jsonl` (GT offset + BPM).

1. Load full track @ 22050 Hz mono.
2. RMS envelope (librosa).
3. Per chunk: mean RMS → `energy_norm` (0–1 within song).
4. Label: `intro | verse | chorus | bridge | climax | outro | other`.

## Run

```bash
# After genre shards merged:
workspace\run_post_genre_merge.bat

# Or section only:
docker compose run --rm genre-chunks python workspace/build_section_chunks.py --resume
```

## Schema

```json
{
  "backend": "energy_heuristic_v1",
  "chunks": [{
    "chunk_idx": 0,
    "t_start": 1.2,
    "t_end": 4.2,
    "position_frac": 0.05,
    "mean_energy": 0.031,
    "energy_norm": 0.22,
    "section": "intro",
    "section_id": 0
  }]
}
```

`section_id`: intro=0, verse=1, chorus=2, bridge=3, climax=4, outro=5, other=6.
