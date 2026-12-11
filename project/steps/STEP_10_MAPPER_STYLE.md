# STEP_10 — Mapper style & chart provenance (planned)

**Status:** v2 done — `build_chart_style.py --ablation`  
**Best:** Kuboken purity **54%** (was 27%), macro **54%** @ k=12, demean by `pack`
**Depends on:** STEP_06 unified dataset, chart training plan approved

## Goal

Learn **chart style** (mapper "handwriting") separate from audio genre/BPM.

## Problem

- ESE fan charts rarely have `NOTESDESIGNER` (~43 files only).
- `pack` folder is not genre and not mapper identity.

## Approach

### A. Chart style vector (unsupervised)

Per song x difficulty, extract normalized features:

- density (notes / beat, not / sec)
- DON:KA, big%, rolls, balloons, gogo%
- IOI histogram, stream vs jack rate
- cascade ratios vs lower diffs

Then PCA / k-means -> 8-32 clusters -> `chart_style_vec`.

Validate on `NOTESDESIGNER` names (Kuboken, etc.).

### B. Disentangle confounds

```
model = audio_feats + BPM + audio_style_vec + chart_style_vec
```

- `audio_style_vec` = PANNs per chunk (STEP_11)
- `chart_style_vec` = how notes are placed

### C. Chart provenance (optional, separate)

- fingerprint note patterns + TITLE fuzzy match
- external Taiko wiki / game song lists
- not required for v0 training

## Inference modes

1. Fixed style cluster preset
2. Reference chart -> encoder -> z (Mapperatorinator MAP-style)
3. Slider between two style embeddings

## Outputs (when built)

- `workspace/data/chart_style.jsonl`
- `reports/mapper_style.md`
