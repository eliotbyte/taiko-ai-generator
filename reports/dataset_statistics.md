# Dataset Statistics — STEP_04

**Date:** 2026-06-17  
**Script:** `workspace/dataset_statistics.py` → `reports/dataset_statistics.json`  
**Method:** Shallow `.tja` parse (per-`COURSE` blocks, char-based note counts) + OGG duration via `mutagen`.

## Objective

Quantitative dataset profile for modeling: difficulties, BPM, lengths, density, note-type mix, multi-diff alignment, outliers.

---

## Totals

| Metric | Value |
|--------|------:|
| `.tja` files | 3,048 |
| Chart blocks (`COURSE` sections) | 11,972 |
| Charts with audio duration | 11,972 (100%) |
| Missing `WAVE:` audio | 0 |

Each file contributes ~3.9 chart blocks on average (multi-difficulty).

---

## Difficulty distribution

| `COURSE` | Charts | Notes |
|----------|-------:|-------|
| Hard | 2,882 | Standard |
| Oni | 2,834 | Standard |
| Easy | 2,823 | Standard |
| Normal | 2,813 | Standard |
| Edit | 386 | Exclude from cascade v0 |
| Dan | 100 | Medley |
| Tower | 20 | BPM ramp |
| Ura `0`/`1`/`2`/`3` | 114 | Hidden difficulties |

### `LEVEL` by standard course (median)

| Course | Median LEVEL | P10–P90 |
|--------|-------------:|---------|
| Easy | 3 | 2–5 |
| Normal | 4 | 2–6 |
| Hard | 5 | 3–7 |
| Oni | 7 | 5–9 |

---

## Multi-difficulty (cascade relevance)

| Metric | Value |
|--------|------:|
| Files with **Easy + Normal + Hard + Oni** | **2,738** (89.8% of all files) |
| Easy hit positions also in Normal (median) | **87.2%** |
| Normal hit positions also in Hard (median) | **80.5%** |
| Note count ratio Normal / Easy (median) | **1.38×** |
| Note count ratio Hard / Normal (median) | **1.58×** |
| Note count ratio Oni / Hard (median) | **1.45×** |

**Interpretation:** For ~90% of songs, full cascade supervision exists. Lower difficulties are largely **positional subsets** of higher ones (~85% Easy slots preserved in Normal). Density grows ~1.4–1.6× per step — matches mapper practice of adding notes, not rewriting from scratch.

Overlap computed per measure index: same measure string position → hit if char ≠ `0`. Not ms-aligned yet (STEP_05).

### Per-pack full-quad files

| Pack | Files | Full quad |
|------|------:|----------:|
| 01 Pop | 675 | 655 |
| 02 Anime | 568 | 547 |
| 07 Game Music | 465 | 433 |
| 09 Namco Original | 717 | 675 |
| 08 Live Festival | 52 | 0 |
| 11 Dan Dojo | 48 | 0 |
| 10 Taiko Towers | 20 | 0 |

**v0 training slice:** packs 01–07 + 09 → **~2,738** quad songs minus edge packs.

---

## BPM

| Stat | BPM |
|------|----:|
| Min | 52.9 |
| Median | 150 |
| Mean | 152.7 |
| Max | 376 |
| P10–P90 | 104 – 200 |

| Flag | Count |
|------|------:|
| Files with `#BPMCHANGE` | 1,073 (35.2%) |

High BPM outliers (280–376): mostly Namco Original / Variety (e.g. `LΔchesis` 376, `Kokorobo` 360). Parser must track BPM stack; fixed-BPM shortcut covers ~65% of files.

---

## Song / chart length

### Audio duration (per chart block, same per file)

| Stat | Seconds |
|------|--------:|
| Min | 19.0 |
| Median | 117.9 |
| Mean | 115.6 |
| Max | 327.4 |
| P90 | 144.9 |

~2 min typical → mel-seq models need ~120 s context or chunked inference.

### Note count (all charts)

| Stat | Notes |
|------|------:|
| Min | 0 |
| Median | 307 |
| Mean | 407 |
| Max | 3,910 |
| P90 | 805 |
| P99 | 1,872 |

### Per standard course — median note count

| Easy | Normal | Hard | Oni |
|-----:|-------:|-----:|----:|
| 156 | 221 | 360 | 533 |

### Measures (comma-terminated)

| Stat | Measures |
|------|--------:|
| Median | 70 |
| P90 | 114 |
| Max | 494 (Dan) |

---

## Notes per second

| Scope | Median NPS | P90 | Max |
|-------|----------:|----:|----:|
| All charts | 2.74 | 6.38 | 30.1 |
| Easy | 1.35 | 2.68 | 20.8 |
| Normal | 1.93 | 3.43 | 21.1 |
| Hard | 3.17 | 5.30 | 27.3 |
| Oni | 4.71 | 7.75 | 30.1 |
| Dan | 15.47 | 23.66 | 29.6 |

Arcade Taiko tops out ~7–10 NPS for Oni; Dan/medley charts inflate corpus (dense rolls).

---

## Note type ratios (corpus-wide)

| Type | % |
|------|--:|
| don (`1`) | 49.1 |
| ka (`2`) | 30.1 |
| big don (`3`) | 5.3 |
| big ka (`4`) | 3.0 |
| don 2P (`A`) | 2.9 |
| roll end (`8`) | 2.6 |
| roll start (`5`) | 1.9 |
| ka 2P (`B`) | 1.6 |
| balloon (`7`/`9`) | 2.3 |
| big roll (`6`) | 1.0 |
| hidden (`F`) | 0.2 |

**Class imbalance:** `0` (rest) dominates grid cells — use sparse event output or weighted loss. Don:ka ≈ **62:38** — not 50/50.

For v0: collapse `A→1`, `B→2`, optional skip `F`.

---

## Outliers

### Densest (NPS > 25)

Mostly **Dan** (`11 Dan Dojo`), **Live Festival** medleys, or Oni with branches + `#BPMCHANGE`. Top: `I Want -765PRO ALLSTARS Version-.tja` Oni @ **30.1 NPS**.

### Sparsest

- `Help Ex Machina.tja` — placeholder charts, **1 note** all diffs
- `Together.tja` Normal — **0 notes** (empty `#START`/`#END`)
- Children's songs Easy @ 0.2–0.3 NPS

### Unusual BPM

52.9 min (slow classical), 376 max (`LΔchesis`). 20 files with BPM > 280.

### Broken / filter candidates

| Issue | Example | Action |
|-------|---------|--------|
| Zero-note chart | `Together.tja` Normal | Exclude |
| Placeholder | `Help Ex Machina.tja` | Exclude |
| Dan-only | `11 Dan Dojo/*` | Exclude v0 |
| Live medley | `08 Live Festival Mode/*` | Exclude v0 |

---

## Modeling implications

### Cascade Easy → Normal → Hard → Oni

| Finding | Implication |
|---------|-------------|
| 89.8% full quad | Strong supervised cascade |
| 87% Easy⊂Normal positional overlap | Prior-diff conditioning high value |
| ~1.4× density step | Stage loss can penalize over/under-density |
| 35% variable BPM | Audio+BPM metadata required; beat tracker alone insufficient |
| Median 118 s songs | Chunk training (4–8 bars per GOCT) or streaming |
| Don/ka imbalance | Weight ka; or stratified sampling |
| Sparse `0` grid | Event-based tokens, not dense frame classification |
| Edit/Dan/Tower | Hold out of v0 |

### Suggested train/val split

- **Include:** ~2,650 files from packs 01–07, 09 with full quad, note_count > 10, no empty courses
- **Exclude:** 08, 11, 10, placeholder charts, optional Edit-only files
- **Stratify** by pack + median NPS bucket

### Sequence length budget (rough)

Oni median 533 events × ~2 tokens ≈ 1,100 tokens/chart. Normal ~440. Within T5/small transformer range; chunk if adding mel cross-attention per frame.

---

## Charts without matching audio

**None** — all 3,048 `.tja` resolve `WAVE:` to readable `.ogg` (confirms STEP_01).

---

## Reproduce

```bash
python workspace/dataset_statistics.py
```

---

## Next step

**STEP_05** — parser: multi-`COURSE` → `(time_ms, note_type)` events; enables exact overlap metrics and unified dataset (STEP_06).
