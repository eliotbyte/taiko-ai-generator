# Research Review — STEP_02

**Date:** 2026-06-17  
**Prerequisite:** `reports/dataset_inventory.md`  
**Project goal (refined):** audio → `.tja` chart generation with **cascading difficulties** — Easy first, then Normal conditioned on Easy, then Hard/Oni conditioned on lower diffs.

## Objective

Survey prior art before parsers and models. Identify what to reuse, what gaps exist for multi-difficulty `.tja` generation, and recommend an approach for our ESE dataset.

## Methodology

Web search + paper/repo review across: Taiko-specific ML, `.tja` tooling, osu!/general rhythm-game chart ML, difficulty conditioning, beat-tracking baselines. Cross-checked against STEP_01 counts and a quick scan of multi-`COURSE` blocks in ESE `.tja` files.

### Dataset fact relevant to multi-difficulty (new)

Of **3,048** `.tja` files in ESE:

| `#COURSE` blocks per file | Count |
|--------------------------|------:|
| 1 | 140 |
| 2–3 | 117 |
| **4** | **2,405** |
| 5+ | 386 |

**2,908 files (95%)** contain multiple difficulties in one file (`COURSE:Easy`, `COURSE:Normal`, `COURSE:Hard`, `COURSE:Oni`, sometimes `Edit`). Same `WAVE:`, same timing — diffs share skeleton, differ in density/patterns. This is unusually good supervision for hierarchical models.

---

## Source reviews

### 1. TaikoNation (Halina & Guzdial, 2021)

| Field | Detail |
|-------|--------|
| **Link** | [arXiv:2107.12506](https://arxiv.org/abs/2107.12506), [ACM PCG 2021](https://dl.acm.org/doi/10.1145/3472538.3472589) |
| **Input** | 23 ms audio slices (mono wav features) + previous note history |
| **Output** | Next 4 note events (7-class: none / don / kat / …) for osu!Taiko `.osu` |
| **Approach** | CNN → LSTM, sliding window, multi-step prediction for **patterning** |
| **Difficulty** | **Single level only** — expert/oni-focused; authors note low-diff is harder |
| **Data** | ~100 curated ranked osu!Taiko charts |
| **License** | Academic paper; code/dataset availability unclear |
| **Fit for us** | Architecture pattern (audio + note history → next notes). **No multi-diff.** Output is osu!, not `.tja`. Small data vs our ~3k charts. |

### 2. KiaiTime (Halina & Guzdial, AIIDE 2021)

| Field | Detail |
|-------|--------|
| **Link** | [AIIDE 2021 demo](https://ojs.aaai.org/index.php/AIIDE/article/view/18916) |
| **Input** | Audio + **notes already placed by human** in editor |
| **Output** | Suggested next chunks (TaikoNation backend) |
| **Approach** | Mixed-initiative co-creation; online adaptation to mapper style |
| **Difficulty** | None — one chart at a time |
| **Fit for us** | Interesting **conditional-on-partial-chart** idea. Analog: use Easy chart as "partial chart" when generating Normal. Not full auto pipeline. |

### 3. TaikoMapper (Hazelstorm et al., UofT CSC413 2022)

| Field | Detail |
|-------|--------|
| **Link** | [GitHub: 413w22-taikomapper](https://github.com/Hazelstorm/413w22-taikomapper) |
| **Input** | Mel spectrogram windows per 1/4 snap + BPM/offset |
| **Output** | Per-snap note presence, then colour (don/kat) — osu!Taiko `.osu` |
| **Approach** | 2× bidirectional GRU seq2seq (`notePresenceRNN` → `noteColourRNN`) |
| **Difficulty** | Train **one model per diff name** (Kantan/Futsuu/Muzukashii/Oni) — pick at train time, **not** cascade |
| **Data** | Ranked osu!Taiko mapsets 2013–2021 |
| **License** | Open source (course project) |
| **Fit for us** | Strong **baseline architecture** for snap-grid Taiko. Fixed tempo only. Extend with diff conditioning or cascade instead of separate models. |

### 4. Taiko ML Chart Simplifier (TCS) — **closest to our cascade idea**

| Field | Detail |
|-------|--------|
| **Link** | [GitHub: kclkoichi/taiko-ml-chart-simplifier](https://github.com/kclkoichi/taiko-ml-chart-simplifier) |
| **Input** | Existing `.tja` chart (hard side) |
| **Output** | Predicted Easy / Normal / Hard `.tja` blocks |
| **Approach** | **Cascaded Keras models** — `oni_to_hard_model.h5`, etc.; density + pattern simplification |
| **Direction** | Hard → easy (simplification), not audio → easy |
| **Data** | User-provided `.tja` in `raw_data/` |
| **License** | Open source |
| **Fit for us** | **Only Taiko + `.tja` ML project found.** Proves cascaded diff models work. We invert direction: audio→Easy, then chart-conditioned densification. Study data prep (`taiko_make_datasets.py`) and diff-split parsing. |

### 5. Mapperatorinator (OliBomby)

| Field | Detail |
|-------|--------|
| **Link** | [GitHub: OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) |
| **Input** | Mel spectrogram + metadata tokens |
| **Output** | Full `.osu` beatmap (all gamemodes) |
| **Approach** | Transformer encoder-decoder, discrete event vocabulary; diffusion for std coordinates |
| **Difficulty** | `difficulty` star rating as **conditioning token**; `gamemode=1` = taiko; `in_context=[MAP,GD]` = guest diff from reference chart |
| **Data** | Large osu! dump, actively maintained |
| **License** | Open source |
| **Fit for us** | **SOTA general pipeline.** Taiko mode exists but outputs `.osu`, not `.tja`. `in_context=MAP` ≈ "generate new diff given existing chart" — directly relevant to Normal|Hard given Easy. Heavy deps; good reference, not drop-in. |

### 6. GOCT — Beat-Aligned Spectrogram-to-Sequence (Yi et al., 2023)

| Field | Detail |
|-------|--------|
| **Link** | [arXiv:2311.13687](https://arxiv.org/html/2311.13687), [demo](https://stet-stet.github.io/goct/) |
| **Input** | 4-beat log-mel chunks + prior chart tokens + **48-dim difficulty embedding** |
| **Output** | Chart token sequence (osu!mania / ITG finetune) |
| **Approach** | Beat-aligned transformer; autoregressive 2-beat windows |
| **Difficulty** | Continuous difficulty value embedded in decoder — **single model, all levels** |
| **Fit for us** | Best published pattern for **difficulty-conditioned** seq gen. Adapt token scheme to Taiko don/ka/roll. Doesn't chain prior diffs explicitly — embedding only. |

### 7. Dance Dance Convolution (Donahue et al., ICML 2017)

| Field | Detail |
|-------|--------|
| **Link** | [PDF](https://cseweb.ucsd.edu/~jmcauley/pdfs/icml17.pdf) |
| **Input** | Audio features |
| **Output** | DDR step chart |
| **Approach** | Two-stage: step **placement** (when) + step **selection** (which arrow); placement conditioned on difficulty |
| **Difficulty** | Explicit difficulty feature — density scales with level |
| **Fit for us** | Foundational. TaikoMapper/TaikoNation fork from here. Placement/selection split maps to presence → don/ka. |

### 8. Dance Dance Gradation — DDG (Nishimura et al.)

| Field | Detail |
|-------|--------|
| **Link** | [HAL chapter](https://inria.hal.science/hal-02128628/) |
| **Input** | Audio + mixed-difficulty training blend |
| **Output** | Chart at **interpolated** difficulty |
| **Approach** | Fine-tune placement model on weighted mix of Easy+Medium charts |
| **Fit for us** | Alternative to cascade: one model, blend ratio → target level. Less control over "Normal = Easy + extra notes" structure. |

### 9. GenéLive! (2022)

| Field | Detail |
|-------|--------|
| **Link** | [arXiv:2202.12823](https://arxiv.org/abs/2202.12823) |
| **Input** | Mel spec + difficulty flag + beat guide |
| **Output** | Love Live! action chart |
| **Approach** | DDC-style BiLSTM; **one model all diffs** beats per-diff instances |
| **Finding** | Multi-diff single model > separate models per level |
| **Fit for us** | Supports **unified model + diff conditioning** over 3 separate trainings. Easy modes remain hard — cascade may help. |

### 10. `.tja` format & parsers

| Source | Role | Link |
|--------|------|------|
| TJAPlayer3 spec | Canonical extended format docs | [iepiweidieng.github.io/TJAPlayer3/tja](https://iepiweidieng.github.io/TJAPlayer3/tja/) |
| Better-taiko-web wiki | Readable spec (WAVE, COURSE, #START) | [GitHub mediawiki](https://github.com/269Seahorse/Better-taiko-web/blob/master/TJA-format.mediawiki) |
| **tja-rs** | Fast Rust parser, Python bindings | [JacobLinCool/tja-rs](https://github.com/JacobLinCool/tja-rs) |
| **tja-js** | JS/Node parser | [jozsefsallai.github.io/tja-js](https://jozsefsallai.github.io/tja-js/) |
| taiko-autochart | WIP PyTorch `.tja` generator | [Script-hpp/taiko-autochart](https://github.com/Script-hpp/taiko-autochart) — checklist only, not usable yet |

**Recommendation:** Use **tja-rs** (speed) or port logic in Python for STEP_05. Must parse **multiple `COURSE` blocks per file** — critical for our task.

### 11. Beat-tracking / heuristic baseline

| Source | Role |
|--------|------|
| **madmom** | Beat/onset tracking ([docs](https://madmom.readthedocs.io/)) |
| librosa | Onset detection, mel spec |
| Drum transcription papers | Kick/snare/hat → don/ka mapping (speculative) |

**Baseline (STEP_08):** madmom beats → place don on downbeats → scale density by diff level (subsample for Easy, add kat/fillers for Hard). No ML, establishes floor metrics.

### 12. osuT5 / BeatLearning / AutoOsu

General osu! transformers (mel → hit events). Same family as Mapperatorinator/osuT5. Useful architecture references; no `.tja`, no Taiko-specific roll/balloon/gogo.

---

## How others handle multiple difficulties

| Strategy | Examples | Pros | Cons |
|----------|----------|------|------|
| **A. Difficulty embedding** | GOCT, Mapperatorinator, DDC, GenéLive | One model; smooth interpolation (DDG) | May not preserve "Easy ⊂ Normal" note alignment |
| **B. Separate models per level** | TaikoMapper | Simple | 4× train cost; weak cross-diff consistency |
| **C. Cascaded chart→chart** | TCS (hard→easy) | Strong structural consistency | TCS ignores audio; we need audio in stage 1 |
| **D. Cascade audio+chart→chart** | *Our target* | Matches mapper workflow; uses ESE multi-COURSE files | More complex pipeline; error propagation |
| **E. Partial chart conditioning** | KiaiTime, Mapperatorinator `in_context=MAP` | Human-like "add difficulty to existing" | Needs good Easy before Normal |

**Literature gap:** No published system does **audio → Easy → Normal → Hard** for Taiko `.tja`. TCS does chart simplification only. TaikoNation/Mapperatorinator do single-level or embedding, not explicit lower-diff conditioning chain.

---

## Comparison vs our ESE dataset

| Approach | Directly usable? | Gap |
|----------|------------------|-----|
| TaikoNation / KiaiTime | No | osu! format, tiny data, single diff |
| TaikoMapper | Partial | osu!, per-diff models, no cascade |
| **TCS** | **High** | Same `.tja`; invert cascade + add audio stage |
| Mapperatorinator taiko | Partial | `.osu` output; needs converter; strong diff token + MAP context |
| GOCT | Partial | Token/beat-align design portable |
| tja-rs / tja-js | **Yes** | Parser only |
| madmom baseline | **Yes** | Floor metrics |

**Our unfair advantage:** 2,405 songs with **4 aligned difficulties** in one file — rare in public ML datasets.

---

## Recommended approach (for STEP_08 / STEP_09)

### Primary: cascaded conditional generation (matches user intent)

```
Stage 1:  audio + BPM/offset  →  Easy chart tokens
Stage 2:  audio + Easy tokens →  Normal chart tokens  
Stage 3:  audio + Easy + Normal → Hard chart tokens
Stage 4:  (optional) same → Oni
```

- **Shared encoder** (mel spec) across stages; **decoder** takes prior diff tokens as context (GOCT/KiaiTime style).
- Train on ESE multi-`COURSE` files: parse all blocks, align to common snap grid (TaikoMapper).
- **Loss:** token CE + optional alignment penalty (Normal should mostly supersede Easy timings).

### Fallback / ablation: single model + diff embedding

One transformer, `COURSE` id or `LEVEL` as embedding (GOCT/Mapperatorinator). Simpler, train once. Run 4 forward passes with diff=Easy/Normal/Hard/Oni. Compare against cascade in eval.

### Baseline stack

1. madmom beat tracker → periodic don (density by level)
2. TCS-style rules (density scaling only, no ML)
3. TaikoMapper-style GRU presence model (single diff)

### Reuse vs build

| Reuse | Build ourselves |
|-------|-----------------|
| tja-rs or spec for parser | ESE-specific multi-COURSE splitter |
| TaikoMapper snap grid + mel windowing | `.tja` writer |
| TCS dataset layout ideas | Cascade training loop |
| Mapperatorinator token ideas | Audio→Easy stage |

**Do not** train on Mapperatorinator weights for `.tja` output — format mismatch. Fine-tune only if we convert ESE → `.osu` (probably not worth it).

---

## Open questions → later steps

### For STEP_03 (format analysis)

- Exact `COURSE` naming variants (`Kantan` vs `Easy`, `Edit`, `Oni` vs `Extreme`)
- How rolls (`5/6/7/8/9`), balloons, `#GOGOSTART`, `#SCROLL` differ across diffs in same file
- Shift-JIS vs UTF-8 prevalence
- Whether lower diffs are strict subsets of higher timings or independent rewrites

### For STEP_04 (statistics)

- % songs with full Easy/Normal/Hard/Oni quad
- Note density ratio Normal/Easy, Hard/Normal per song
- Timing alignment: % notes in Normal that share timestamp with Easy

### For STEP_08 (baseline)

- Metrics: onset F1, density error, pattern n-gram match, playability constraints
- Human eval protocol (small sample)

### For STEP_09 (training plan)

- Cascade vs single-model ablation order
- Whether stage 1 can be pretrained on all diffs (easier signal) then fine-tuned cascade
- Exclude packs `08`, `11` from v0?

---

## Summary recommendation

1. **Parser first** (STEP_05) — multi-`COURSE` `.tja` → aligned token sequences per diff.
2. **Baseline** — beat tracker + density scaling; TaikoMapper-style GRU for single-diff floor.
3. **Main model** — **cascaded audio+chart→chart** (user's idea); TCS proves cascaded diff models on `.tja`; KiaiTime/Mapperatorinator prove partial-chart conditioning.
4. **Ablation** — unified transformer + diff embedding (GOCT/GenéLive).
5. **Borrow** mel/snap grid from TaikoMapper, beat-alignment from GOCT, parser from tja-rs.

Training remains forbidden until STEP_09 human approval.
