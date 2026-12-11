# Dataset Inventory — STEP_01

**Date:** 2026-06-17  
**Dataset:** `dataset/ESE` (ESE Taiko pack collection)  
**Script:** `workspace/inventory_dataset.py` → `reports/dataset_inventory.json`

## Objective

Catalog what training data exists before parsing or modeling.

## Methodology

- Walk `dataset/ESE` read-only (skip `.git`).
- Count files by extension and pack.
- Treat one **song** = folder containing at least one `.tja`.
- Pair charts to audio via `WAVE:` header in each `.tja` (same folder, case-insensitive fallback).
- Flag audio not referenced by any `WAVE:` in its folder.
- Sample readability: first 4 KB of every `.tja` with UTF-8 / Shift-JIS fallbacks.

## Structure

```
dataset/ESE/
├── box.def
├── 01 Pop/          … genre packs
├── 02 Anime/
├── …
└── 11 Dan Dojo/
    └── <song folder>/
        ├── <song>.tja
        └── <song>.ogg   (typical)
```

Each pack has `box.def` (song list metadata). Songs live in subfolders; most have one `.tja` + one `.ogg`.

## Counts

| Metric | Value |
|--------|------:|
| Packs | 11 |
| Song folders (with `.tja`) | 2,879 |
| `.tja` chart files | 3,048 |
| `.ogg` audio files | 3,194 |
| Other | `box.def` (64), `.t3u8` (48, Dan Dojo), 1 `.png`, repo README/validator |

**Note:** `.tja` > song folders because some songs have multiple difficulties / variants in separate files (e.g. `Yell Ex Machina.tja` + `Yell Ex Machina (Anomaly).tja`).

### Per-pack (tja / ogg)

| Pack | `.tja` | `.ogg` |
|------|-------:|-------:|
| 01 Pop | 675 | 673 |
| 02 Anime | 568 | 566 |
| 03 Vocaloid | 125 | 125 |
| 04 Children and Folk | 144 | 144 |
| 05 Variety | 145 | 145 |
| 06 Classical | 89 | 85 |
| 07 Game Music | 465 | 444 |
| 08 Live Festival Mode | 52 | 151 |
| 09 Namco Original | 717 | 700 |
| 10 Taiko Towers | 20 | 18 |
| 11 Dan Dojo | 48 | 144 |

## Chart ↔ audio pairing

| Check | Result |
|-------|--------|
| Every `.tja` has resolvable `WAVE:` file | **3,048 / 3,048** |
| Unreadable `.tja` (sample) | 0 |
| Missing `WAVE:` field | 0 |

**Orphan / extra audio:** 200 `.ogg` files not referenced by any `WAVE:` in their folder.

Main patterns:

1. **`08 Live Festival Mode`** — many alternate vocal `.ogg` per medley chart; one `.tja` references one mix, others are unused extras.
2. **`11 Dan Dojo`** — dan course structure: multiple `.ogg` per folder, `.t3u8` playlists; only some tied to `.tja`.
3. **`09 Namco Original`** — loose files like `1STPAI.ogg` at pack root without `.tja`.
4. **Alt takes** — e.g. `Shin Zombie (No Demo).ogg` alongside main track.

For ML: use **paired (tja, wave)** rows only unless you explicitly want multi-audio augmentation.

## File formats

| Extension | Role |
|-----------|------|
| `.tja` | Chart + metadata (TITLE, BPM, OFFSET, WAVE, COURSE, note digits 0–9, A/B, drumroll/balloon) |
| `.ogg` | Audio (Vorbis) — sole audio format in dataset |
| `.def` | Pack / dan definitions |
| `.t3u8` | Dan Dojo playlist sidecars |
| `.png` | Rare jacket art |

Example chart header (`09 Namco Original/wonderful ROUTINE/wonderful ROUTINE.tja`):

```
TITLE:wonderful ROUTINE
BPM:160
WAVE:wonderful ROUTINE.ogg
OFFSET:-1.625
COURSE:Oni
LEVEL:10
#START
1001002211002200,
...
```

## Issues / unknowns

- **Multi-difficulty:** Some folders may share one `.ogg` across multiple `.tja` — not counted separately here; STEP_04 should quantify.
- **Encoding:** Charts use UTF-8 or Shift-JIS; parser must handle both (STEP_03).
- **Dan Dojo (`11`):** Course medleys — special structure; may need separate handling or exclusion from initial training slice.
- **Live Festival (`08`):** Low tja/ogg ratio — good for chart diversity, noisy for naive 1:1 pairing stats.
- **License:** ESE pack — confirm redistribution / ML use before publishing models (not verified in this step).

## Implications for ML

- **~3k supervised (audio, chart) pairs** at chart-file granularity — solid for seq2seq / frame-classification baselines.
- Input: `.ogg` + metadata (BPM, OFFSET) from `.tja`.
- Output: note events per difficulty block inside `.tja`.
- Start with packs **01–07, 09** (clean 1:1-ish layout); treat **08, 11** as edge cases.

## Next step

**STEP_02** — survey prior art (TaikoNation, TaikoMapper, Mapperatorinator, TJA parsers) → `reports/research_review.md`.
