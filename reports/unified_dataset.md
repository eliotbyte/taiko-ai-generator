# Unified Dataset — STEP_06

**Date:** 2026-06-17  
**Builder:** `workspace/dataset_builder.py`  
**Outputs:** `workspace/data/unified.jsonl`, `split.json`, `skipped.jsonl`, `build_stats.json`  
**Sample:** `reports/unified_sample.json`

## Objective

Single internal representation: audio path + metadata + timed events per difficulty, ready for STEP_07 (audio) and training.

---

## Schema (version 1)

One **song** = one JSON line in `unified.jsonl`.

```json
{
  "schema_version": 1,
  "id": "01 Pop/song_folder",
  "tja_path": "dataset/ESE/.../song.tja",
  "audio_path": "dataset/ESE/.../song.ogg",
  "pack": "01 Pop",
  "title": "...",
  "subtitle": "--Artist/Series",
  "bpm": 159.0,
  "offset": -1.714,
  "demostart": 92.28,
  "duration_sec": 121.685,
  "has_bpmchange": false,
  "split": "train",
  "difficulties": {
    "Easy": {
      "level": 3,
      "balloon": [20],
      "note_count": 137,
      "events": [
        {"time": 1.3049, "type": "DON", "gogo": false, "scroll": 1.0}
      ]
    },
    "Normal": { "...": "..." },
    "Hard": { "...": "..." },
    "Oni": { "...": "..." }
  },
  "cascade_overlap": {
    "easy_in_normal": 0.9516,
    "normal_in_hard": 0.9848,
    "hard_in_oni": 0.92
  }
}
```

### Field rules

| Field | Unit / type | Notes |
|-------|-------------|-------|
| `time` | **seconds** (float, 4 dp) | From parser `time_ms / 1000` |
| `type` | fixed enum | See below |
| `offset` | seconds | First beat vs audio start |
| `id` | string | `pack/song_folder` — stable song key |
| `split` | `train` \| `val` | Assigned at build time |

### Event type enum

`DON`, `KA`, `DON_BIG`, `KA_BIG`, `ROLL_START`, `ROLL_BIG_START`, `BALLOON_START`, `ROLL_END`, `BALLOON_BIG_START`, `DON_2P`, `KA_2P`, `HIDDEN`, `UNKNOWN`

REST events are **not exported** (sparse event lists only).

### Included difficulties (v0)

Only `Easy`, `Normal`, `Hard`, `Oni`. Edit / Dan / Tower / ura omitted.

---

## Build results

| Metric | Value |
|--------|------:|
| Total `.tja` scanned | 3,048 |
| **Included songs** | **2,737** |
| Skipped | 311 |
| Train songs | 2,486 |
| Val songs | 251 (~9.2%) |

### Events exported

| Difficulty | Total events |
|------------|-------------:|
| Easy | 398,606 |
| Normal | 581,273 |
| Hard | 954,924 |
| Oni | 1,431,386 |

### Skip reasons (no silent loss — all in `skipped.jsonl`)

| Reason | Count | Explanation |
|--------|------:|-------------|
| `excluded_pack` | 120 | Packs 08, 10, 11 |
| `missing_difficulty` | 190 | No full Easy/Normal/Hard/Oni quad |
| `empty_difficulty` | 1 | `02 Anime/Together` — Normal has 0 notes |
| `parse_error` | 0 | |
| `missing_audio` | 0 | |

---

## Train / val split

**Strategy:** split by **song id**, never by individual notes.

```
split = "val"  if SHA256(song_id) % 10 == 0
         "train" otherwise
```

- Deterministic, reproducible
- ~90/10 ratio
- Same song never appears in both splits (all 4 diffs stay together)

Manifest: `workspace/data/split.json` (`train_ids`, `val_ids`).

**Optional stratification** (STEP_09): rebalance by pack if needed — current split is hash-only.

---

## Inclusion criteria (v0)

1. Pack ∉ {08 Live Festival, 10 Taiko Towers, 11 Dan Dojo}
2. Parse OK
3. Audio file resolves
4. All four standard difficulties present
5. Each difficulty `note_count >= 1`

---

## Cascade training usage

Per song record supports:

```
Stage 1: audio + metadata → difficulties.Easy.events
Stage 2: audio + Easy events → difficulties.Normal.events
Stage 3: audio + Easy + Normal → difficulties.Hard.events
Stage 4: → difficulties.Oni.events
```

`cascade_overlap` precomputed for QC filtering (e.g. drop if `easy_in_normal < 0.5`).

---

## File layout

```
workspace/data/
  unified.jsonl      # 2737 lines, ~full dataset
  split.json         # train/val id lists
  skipped.jsonl      # 311 excluded + reason
  build_stats.json   # summary counts

reports/
  unified_sample.json  # first 5 songs, trimmed events
```

### Reproduce

```bash
python workspace/dataset_builder.py
```

---

## Sample event (from `unified_sample.json`)

```json
{"time": 7.3426, "type": "DON_BIG", "gogo": true, "scroll": 1.0}
```

---

## Next step

**STEP_07** — audio analysis: mel spectrogram params, chunk length, alignment to `time` field, confirm offset handling.
