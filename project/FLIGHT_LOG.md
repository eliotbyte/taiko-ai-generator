# Flight Log — Taiko chart training

Chronological log of experiments, infrastructure and conclusions.  
**Last updated:** 2026-12-13

---

## 2026-12-12 — restart: data, lossless format, SlotNet

### Data
- **OFFSET sign**: note time was `offset + chart_ms` while the audio was shifted by −offset → in every past
  experiment all notes sat 2×|OFFSET| (1.5–4 s) before their sound. Fixed; onset z 0.39 → 2.03.
- **Mid-measure commands** (#BPMCHANGE/#DELAY/#SCROLL/#GOGO/#MEASURE) were applied at the end of the measure: 343 songs
  had shifted notes (median 0.31 s, p90 1.8 s). Now a token stream, as in TJA.
- **Duplicate ids** in `unified.jsonl` (135 records: cover/original in one folder) — the cache key now comes from the TJA path.
- **Lossless format** `tickchart`: 48 ticks per whole note over the course's own measures, 10 classes (DON, KA,
  big notes, rolls, balloons, END). Notes off the grid 0.11%, exact round trip for 99.75% of courses; ~10 "gimmick" songs excluded.
  A 1/16 grid lost 3–5% of notes (triplets); DON/KA-only lost rolls, balloons and big notes.
- Alignment gate on the cache (spectral-flux z ≥ 0.8 ≈ librosa z 1.0): ~180/2737 songs excluded.

### VRAM
Windows/WDDM silently spills VRAM overflow into shared RAM — training "hangs". Now
`set_per_process_memory_fraction(0.9)` (OOM instead of a slowdown) and a `vram=` log line every 100 steps.

### Model and ablations (val 232 courses, 12k steps; baselines: rhythm template without audio f1@K 0.632, onset 0.341)

| run | f1@K | decoded F1 | density | colour (majority 0.699) |
|---|---|---|---|---|
| abl-base | 0.720 | — | — | 0.721 |
| abl-masked (MASK input + iterative generation) | 0.721 | 0.590 | 0.56 | 0.773 |
| abl-masked-lvl-aug (+LEVEL, augmentations) | 0.725 | 0.668 → **0.719** with calibration | 1.02 | 0.722 |
| big-v1 (CNN 32/64/128, d384×6, EMA, 20k) | 0.715 | 0.724 | 1.02 | 0.724 |

- Plateau by ~3k steps at any size: the presence loss barely drops even on train → the limit is information
  (audio features), not capacity. The type loss drops on train but not on val → colour overfits.
- **Colour ceiling**: for one charter, in the Hard and Oni courses of the same song, a shared note has the same colour only ~80% of the time.
- **Decoding**: iterative "where" commits rests first and under-places notes (density 0.74–0.82);
  hybrid "where" in one calibrated pass + iterative type — 0.719 at density 1.02.
  KA-share calibration is worse (colour 0.53); sampling (T 0.5/1) is worse in F1 and realism.
- **Realism** (`error_analysis.py`): the model gravitates to beats (Easy 97% of notes on beats vs 85% in GT, Normal
  90/73); density correlation over 4-beat windows 0.4–0.6. Density calibration per beat-position group: posTV 0.133 → 0.073
  at −0.024 F1 — on by default in the generator.

### Holdout (big-v1, 50 songs / 193 courses)
decoded F1 **0.741** (Easy 0.693, Normal 0.716, Hard 0.762, Oni 0.791), density 0.98, colour 0.696 (majority 0.665).

### Other
- `player/`: the same OFFSET and mid-measure command bug, plus notes of all branches were stacked. Parser rewritten, checked
  against Python on 400 songs. The generator writes `outputs/slotnet/golden/` — the player uses it by default.
- `tempo.py`: BPM exact 85% (98.7% up to octave), grid usable in 79%, downbeat ~48%.
- `export_onnx.py`: int8 7 MB, difference from PyTorch < 0.008.

### Next
The most likely lever is audio features: a pretrained music encoder (MERT etc.) or source separation into
stems (drums/vocals). Requires downloading weights.

---

## 2026-06-20 — v0.5 build + compare + v0.6 hardening + Phase 2 (fail)

### Session goal

Bring up **v0.5** (DON/KA AR + difficulty conditioning), honest eval on **golden 10**, inspect preds in the **chart compare player**.

---

### v0.5 — what was implemented

| Component | Path |
|-----------|------|
| Difficulty scoring | `workspace/train/score_chart_difficulty.py` → `outputs/v05/difficulty_normal.json` (2546 songs) |
| Dataset | `workspace/train/v05_dataset.py` — full-song tokens, sustain chunks excluded |
| Model | `workspace/train/v05_model.py` — cross-attn AR + difficulty scalar |
| Grammar | `workspace/train/v05_grammar.py` |
| Train | `workspace/train/train_v05.py` |
| Inference | `workspace/inference/pipeline_v05.py` |
| Golden export | `workspace/generate_golden_charts.py --model v05` |

**Vocab:** 37 tokens (BOS/EOS/PAD + DON/KA + GAP_0..31)

---

### v0.5 — first full train (30 ep, AMP, lr=3e-4)

```
best golden_f1 = 0.407 @ ep3 (ep5–9 tie)
ep30: loss=0.676, golden_f1=0.365
comp_bad = 0/10 all epochs
vs v0.1 baseline 0.210 → ~2×
```

**Pattern:** loss drops, golden F1 plateaus @ ep3 — the classic train/infer gap (teacher forcing vs AR decode).

**Ckpt:** `workspace/train/outputs/v05/v05_donka_ar.pt` (best ep3 weights) — **later lost from disk**, only `v05_report.json` remains.

---

### Chart compare player

- `player/` — GT (top) vs pred (bottom), Normal course
- `player/vite-plugin-taiko-assets.ts` — auto-pick `v05/golden` if manifest exists, else `m4/golden`
- `workspace/generate_golden_charts.py --model v05` → `outputs/v05/golden/*_{gt,pred}.tja` + manifest

**Run:** `cd player; npm run dev` → http://localhost:5173, course **Normal**.

---

### Problem: preds = steady metronome

Pred vs GT on golden (10 songs):

| | pred (v0.5 decode) | GT Normal |
|--|-------------------|-----------|
| DON / KA | 3983 / **0** | 1986 / **1013** |
| unique measures | **28** / 1008 | **506** / 1112 |
| top pattern | `1000100010001000` in ~99% of measures | varied phrases |

**Diagnosis:** the model decodes `GAP_3 → DON → GAP_3 → DON…` — it hits the **timing** (F1≈0.41) but **0 KA**, no phrases. Not an export/player bug — collapse in AR decode.

---

### Incident: bad checkpoint + invalid compare

After losing the ep3 ckpt, retrained 3 ep / 30 ep with AMP:

```
ep1 golden_f1=0.353 → ep2 loss=NaN / 9.8 → ep3+ golden_f1=0.007
pred: 100% DON metronome, ka=0
```

Compare showed **garbage preds** (F1=0.007 ckpt).  
**Actions:** `v05_donka_ar.pt` → `v05_broken.pt`, golden manifest marked stale.

---

### v0.6 Phase 0 — training hygiene

Changes in `train_v05.py`:

- default `--no-amp`, `lr=1e-4`, `grad_clip=0.5`
- skip a batch only on **NaN/Inf** (not on loss>50 — that kills ep1 at random init, CE~60)
- per-epoch ckpt: `v05_ep{NN}.pt`, best: `v05_best.pt`
- golden eval: `ka_ratio`, `unique_bars`, `top_bar_pct` (`train/golden_pattern.py`)

**Smoke 3 ep (stable, no AMP):**

```
ep1 loss=2.09  golden_f1=0.312
ep2 loss=1.11  golden_f1=0.250
ep3 loss=1.04  golden_f1=0.406  ← reproduced the old best
```

Golden preds regenerated. Compare valid again, but **ka=0, top=99%** — the same collapse.

---

### v0.6 Phase 2 — scheduled sampling + grammar train + KA weight

**Added:**

- Scheduled sampling: `p_teacher = max(0.1, 1 - (ep-1)/(epochs-1))`
- `--grammar-train` default True
- KA class weight ×2.0 in CE
- `--resume` for ckpt

**Run 1 (slow):** grammar mask Python loop 2048×/forward → **~60 min/ep**. Ep1: F1=0.355, ka=0, top=51%. Killed at ep2.

**Optimization:** vectorized `apply_grammar_mask_seq()` in `v05_grammar.py` → **~8 s/100 batches**, ~5 min/ep.

**Run 2 (668367, 10 ep, resume v05_ep01.pt):**

| ep | loss | golden_f1 | ka | top pattern | p_teacher |
|----|------|-----------|-----|-------------|-----------|
| **1** | 1.16 | **0.407** | 0% | DON 93% | 1.00 |
| 2 | 19M | 0.005 | **100%** | KA 99% | 0.89 |
| 3–10 | 140M–430M | ~0.005–0.007 | flip | collapse | ↓ |

**Best saved @ ep1** — Phase 2 sampling **blew up** from ep2: loss → millions, the model flipped from DON-only to KA-only.

**Likely causes:**

1. Scheduled sampling mix forward **without grammar** → illegal prefix → gradient explosion
2. KA weight ×2 + sampling → flip collapse the other way
3. No batch skip on exploding loss after ep1

Golden preds regenerated from `v05_best.pt` (ep1 weights).

---

### Artifacts at the time

| Path | Notes |
|------|-------|
| `outputs/v05/v05_best.pt` | **best deploy** golden_f1=0.407 @ ep1 (Phase 2 run) |
| `outputs/v05/v05_donka_ar.pt` | same weights (best loaded at end) |
| `outputs/v05/v05_ep01.pt` … `v05_ep10.pt` | per-epoch snapshots |
| `outputs/v05/v05_broken.pt` | collapsed ckpt, F1=0.007 — do not use |
| `outputs/v05/v05_report.json` | Phase 2 history |
| `outputs/v05/golden/` | GT + pred .tja, manifest (from v05_best) |
| `outputs/v05/difficulty_normal.json` | 2546 songs |

---

### Conclusions

1. **F1 ≠ playability.** golden_f1=0.407 with a DON-only metronome — the metric catches timing, not patterns.
2. **Chunk val lies**; golden 10 is the only honest metric (known since M3).
3. **AMP + lr=3e-4** → NaN; **no-amp + 1e-4** is stable.
4. **Scheduled sampling** in its current form is **broken** — needs grammar on the mix forward, a slow ramp, skipping exploding batches.
5. **Next lever without sampling:** KA weight + grammar-only train + mask sustain loss (Phase 3), or a phrase-level encoder (v0.7).

---

### Commands (at the time)

```powershell
# Train (stable defaults)
python -u workspace/train/train_v05.py --no-amp --lr 1e-4 --batch-size 4 --epochs 15 --eval-every 1

# Golden export + compare
python workspace/generate_golden_charts.py --model v05 --ckpt workspace/train/outputs/v05/v05_best.pt
cd player; npm run dev
# http://localhost:5173 — course Normal
```

---

### Next (not done)

- [ ] Fix scheduled sampling (grammar on mix, slow ramp, loss guard)
- [ ] Phase 3: mask sustain loss instead of excluding chunks
- [ ] Richer deploy gate: F1 + ka_ratio + unique_bars (not F1 alone)
- [ ] Update player README / PROJECT_STATE tooling checkboxes

---

## 2026-12-12 — post-mortem and cleanup

- Root cause of all failures found: note time = `offset + chart_ms` (`chart_parser.py`), while `grid.offset_pad`
  additionally padded the audio by |offset| → notes 2×|OFFSET| (1.5–4 s) before their sound.
  Onset z-score at note times: 0.39 as in the pipeline vs 1.31 after the shift (20 train songs).
- Also: `chunk_mel[:64]` covers 29–55% of a chunk; AR models see 1 mel frame per slot.
- `git init`, snapshot of all code (`9593699`); removed SD-inpaint, datasets, all checkpoints, genre/style features,
  versioned code v02–v10. Plan: `PLAN_2026-12.md`.

## 2026-12-12 — OFFSET fix (plan step 2)

- `chart_parser.py`: time = `-OFFSET + chart_ms` (seconds of the audio file), the BPM timeline too.
- `grid.offset_pad` = `max(0, OFFSET)`: padding is needed only if the first measure is before the audio starts (OFFSET > 0).
- Parser test `test_wonderful_routine` asserted `time_ms < 0` — it locked in the bug; fixed.
- `unified.jsonl` regenerated (2737 songs, as before).
- New gate `check_alignment.py` / `test_alignment.py`, 200 songs: **z_mean 2.03, 95% z≥1** (was ~0.4).
  The bad ones are mostly BPM changes: snapping in `build_snap_grid` loses notes / residual shift of 20–250 ms.
- `boredom/difficulty` scores do not depend on audio — still valid.
  `reports/variable_bpm_eval*` (beat tracking) was computed against shifted GT beats — do not trust.

## 2026-12-12 — rolls and MERT

- **Rolls/balloons** were generated but fragmented: 33% of rolls were immediately followed by another one of the same kind (5% in human charts),
  46% shorter than a beat (13%), median 1.25 beats (2.4). `generate.consolidate_sustains` glues fragments (gap ≤ 1 beat) and turns
  rolls < ½ beat into a hit; `max_roll_beats` 4→8. After: 1180 rolls / 530 balloons, median 2.5 beats
  (GT: 1302 / 673, 2.4).
- **MERT-v1-95M** (m-a-p, rev `12af15f`, HF cache in `workspace/cache/hf`), frozen, 75 Hz.
  Linear probes per layer (160/60 songs, `reports/mert_probe.json`, features include one-hot difficulty and
  position in beat, AP on a balanced sample): difficulty+position only 0.928, mel ±2 frames 0.943,
  MERT 1 frame 0.950–0.955 (all layers nearly equal). Colour AP: 0.39 / 0.43 / ~0.48.
- Cache of layers 4 and 8: `slotnet/mert_cache.py`, 2737 songs, 18 min, 68 GB (`workspace/cache/mert`).
  Model: `--mert` → softmax layer mix, ±1 MERT frame per tick, MLP, added to the mel branch.
- `mert-v1` = big-v1 settings + `--mert`, 14.3M parameters, ~50 s per 100 steps. Best step 12k.
  Holdout, 193 courses:

  | | f1@K | dec f1 global | dec f1 group | posTV group | densCorr | color |
  |---|---|---|---|---|---|---|
  | big-v1 | 0.731 | 0.741 | 0.714 | 0.072 | 0.515 | 0.696 |
  | mert-v1 | **0.741** | **0.745** | **0.720** | **0.067** | **0.533** | 0.695 |

  A small steady gain in note placement, colour unchanged. Plateau still around 12k steps.
  Conclusion: audio features are not the main limit. Next: label ambiguity (colour, which notes to pick
  within a measure) and conditioning on style/charter.
- Player charts regenerated with `mert-v1`.

## 2026-12-12 — drums (Demucs), style, note balance

- **Demucs htdemucs** (`slotnet/drums_cache.py`, `--subset probe`): drum stem → log-mel on the mel.npy grid,
  220 songs, ~0.5 songs/s (whole dataset ~1.6 h). Probes (`slotnet/drums_probe.py`, `reports/drums_probe.json`),
  presence / colour AP: mel 0.940 / 0.426, drums 0.938 / 0.460, mel+drums 0.943 / 0.451. Weaker than MERT (colour ~0.48) —
  full run and model input postponed.
- **Style conditioning** (`--style`): 6 chart numbers (density, KA share, 8ths, 16ths, big notes, rolls) — from GT in training
  with 20% dropout, at generation the course:level medians stored in the checkpoint (`--style default|oracle|none`,
  `--style-set`). `style-v1` = mert-v1 + `--style`, 14.4M, 16k steps, best 12k. Holdout:
  oracle dec f1 0.754, default 0.744, none 0.745 (mert-v1 0.745). KA with default style 0.22 vs GT 0.34
  (Easy 0.04 / 0.25). The model nearly ignores the condition — argmax still drifts to DON.
- **Post-processing in generate** (`--raw` turns it off): `drop_adjacent` — of two hits on adjacent ticks keeps
  the more confident one (present in 35/50 Oni charts, 4/50 in human charts); `rebalance` — recolours the hits closest by p_type up to
  the KA share (course:level median) and big-note share (course:level mean over train), rolls → balloons up to 35%.
  Holdout, 51 songs: KA 0.22/0.29/0.38/0.44 (GT 0.26/0.30/0.37/0.44), big notes 15/11/7/5% (GT 18/14/9/6%).
- Open: too few rolls+balloons (Oni 4.8 per chart, GT 8.0); too few repeated measures on Hard/Oni (3–4% vs 5–8%),
  too many on Easy (27% vs 12%).

## 2026-12-13 — repeated measures, rolls, mel-only student, browser generator

- **generate**: `add_sustains` (hits followed by ≥ 2 free beats → rolls, up to the course:level roll rate of train
  charts) and `repeat_motifs` (copy the measure 1/2/4 back when the mel features are close and the onsets mostly agree,
  up to the train repeat rate; in train charts a measure is repeated in 22–59% of such audio repeats).
  Holdout, 51 songs, GT / before / after: rolls+balloons per chart Easy 12.5 / 7.7 / 11.0, Normal 12.3 / 8.7 / 10.9,
  Hard 10.2 / 8.3 / 9.6, Oni 8.0 / 4.8 / 6.8; repeated measures 0.36 / 0.28 / 0.32, 0.32 / 0.11 / 0.18,
  0.26 / 0.06 / 0.14, 0.19 / 0.04 / 0.12. Onset F1 −0.002…−0.006.
- **Distillation** (`train.py --teacher --kd-alpha 0.5 --kd-mert 0.5`): `kd-v1`, mel only, 13.7M, teacher `style-v1`,
  16k steps, 2.1 h. Holdout (oracle style) f1@K 0.742, decoded 0.755 — the teacher has 0.742 / 0.754, big-v1 (mel only,
  no teacher) 0.731 / 0.741. Per course within ±0.004 of the teacher. MERT is no longer needed at inference.
- **Browser generator** (`player/generate.html`, `player/src/gen/`, `slotnet/export_onnx.py`): encoder and context
  as two ONNX graphs (the CNN runs once per song; chunked encoding is exact, receptive field ±21 frames < 24).
  ONNX vs PyTorch: max |Δp| 1e-6 (fp32), 0.03 (int8 context). TS ports of log-mel (max |Δ| vs librosa 2e-7),
  MaskGIT decoding and all post-processing; on 4 holdout courses with the GT grid TS vs Python onset agreement 0.98–0.99.
  WebGPU: ~3 s per difficulty for a 2-min song (+ ~2 s analysis); WASM ×8 threads ~40 s.
- **Tempo for an arbitrary track** (`tempo.ts`): autocorrelation seeds → fold sharpness fine search → snap to an integer
  BPM → downbeat by spectral change at bar lines. 400 constant-BPM charts: BPM exact 91% (100% up to ×2 / ÷2 / ×3/2),
  beat phase within 30 ms 93% of those, downbeat ~81%. Half-beat errors (~7%) cost Easy/Normal a lot (onset F1 0.44 →
  0.69 on one song after a manual ½-beat shift), Oni little. A model-confidence pick among 8 half-beat shifts was worse
  (phase 54%, downbeat 19% on 37 songs), so was on-beat vs off-beat Normal note probability (28/34 vs 32/34);
  the page has a manual "grid +½ beat" button instead.
- **Trim** (`trim.ts`): from the first sound to a bar line where the music changes (4-bar spectral change, 4/8-bar
  phrase bonus, energy drop after), at most 2:15 (90% of dataset songs are ≤ 2:25), then a one-bar fade-out.

---

## 2026-12-13 — course cascade, song metadata, Ura, everything automatic in the browser

### Data
- Course nesting in the dataset: 96% of Hard hits sit on an Oni hit, 94% Normal on Hard, 94% Easy on Normal; the
  shared notes have the same colour 72–86% of the time. Gogo is the same in all courses (99% of ticks).
- Ura (`COURSE:Edit`): 377/2737 songs, levels 8–10 (9 and 10 most often). Added to the cache (v4, mel reused).
- Header fields: SONGVOL/SEVOL set in 12 charts of 2737 (all 100) — nothing to learn; the browser normalizes the cut's
  loudness instead. SCOREINIT/SCOREDIFF are formula values (AC15 era: 1M for an all-GOOD full combo) — computed, not
  learned. GENRE: not in the TJAs, taken from the pack folder (8 genres). DEMOSTART: in every chart.
- Balloon hit counts: the old flat "4 per beat, at least 5" asked 2–2.5x the dataset's count on Easy/Normal (median
  relative error 133% / 73%). Now per course hits per second of balloon (Easy 4.8, Normal 6.0, Hard 8.5, Oni 10.7,
  Ura 12.9; error 15–20%). Balloon length and count per chart of the model were already like GT.

### cascade-v1 (kd-v1 + inputs: next harder course's chart by audio frame, gogo; Ura course; encoder frozen; 10k steps, KD from style-v1 where the teacher sees the same)
- With the GT chart above (teacher forcing, oracle style), holdout decoded F1: Easy 0.707 → 0.782, Normal 0.740 → 0.786,
  Hard 0.773 → 0.821, Oni 0.797 → 0.800, Ura 0.775 (5 songs).
- From audio (`cascade_eval.py`: Oni decoded, then Hard given it, …; default style, no gogo): F1 0.720 vs 0.718 with
  every course on its own and 0.721 for kd-v1 — no gain: kd-v1 already nests its courses (91–98%), errors of the
  generated Oni carry down. Nesting goes up to 97–99.7% (GT 93–96%). Kept for the structure (changing Oni redoes the
  easier courses from it), Ura and gogo.

### meta-v1 (`slotnet/meta.py`: beat tokens from the frozen encoder, mean/max pooled + mean mel; Transformer 3.4M)
Holdout (51 songs): gogo F1 0.69 per beat; demo start within 2 bars 63%; genre accuracy 35% (val 60%); star level MAE
Easy 0.49 / Normal 0.68 / Hard 0.65 / Oni 0.74 / Ura 0.32 (median baseline 0.94 / 1.49 / 1.69 / 1.71 / 0.83), within
±1 star 75–83%; Ura AUC 0.54 (val 0.73; 6 holdout songs with Ura). In the browser: gogo sections shorter than 2 bars
dropped and gaps under 2 bars filled (same F1, 2 sections per song instead of 3.3; GT median 3); the demo start is
taken outside the first 15% of the cut (the model rates the intro about as high as the chorus).

### Browser
Drop a track → cut, tempo, meta, then Oni → Hard → Normal → Easy (→ Ura) on WebGPU in ~6 s for a 2:09 cut (WASM ×8
under a minute). Star changes regenerate that course and the easier ones; one `.tja` with every course, GENRE, MAKER,
DEMOSTART, SCOREMODE 2 values, #GOGOSTART/#GOGOEND, loudness-matched WAV.

### Tempo drift (web generator)
- 925/2737 songs have #BPMCHANGE; in ~18% of the songs with many small changes (live recordings, rubato) the
  beats really leave a constant grid (p90 residual > 30 ms). The 400-song tempo test held constant-tempo songs only
  (drift over 2 min there: median 0 ms, p90 6 ms, fractional BPMs included).
- `trackBeats` (`tempo.ts`): the constant grid is followed in 16-beat windows (phase shift ≤ 0.12 beat, period change
  ≤ 2% per window, small changes preferred), smoothed by a local linear fit over ±8 beats; used only when it leaves
  the constant grid (p90 > 20 ms) and sits on ≥ 5% more onset energy (otherwise a window that slipped onto the
  off-beat wins). Beats within ±30 ms of GT: drifting songs 66.6% → 70.5% (My Sharona 26 → 100, Ookami Shounen 56 → 97,
  Tondemo-Wonderz 48 → 94, Yomi no Izanami 75 → 97; Nagoya-bayashi 31 → 0), constant songs 87.1% → 87.1%.
  A first DP tracker (Ellis 2007) was worse on both (71% / 78%).
- Tracked grids: one BPM per measure (rounded to 0.001, measure starts accumulated from the rounded values, so the
  TJA timing is exact), `#BPMCHANGE` per measure; the per-tick BPM goes to the model's log_bpm input.
- "Atarashii Hikari" (BPM 181.76 in the header, 492 #BPMCHANGE between 174 and 188): its mean tempo 179.96 was found
  right; the grid was half a beat off (the "grid +½" button).
- Star levels: non-decreasing Easy ≤ Normal ≤ Hard ≤ Oni instead of strictly increasing (equal neighbours in 7–21% of
  the dataset's songs).

### Tempo changes (web generator)
- Test set: 150 songs whose GT beats change tempo for real (median-smoothed beat period varies >= 6%), plus 150
  more for a held-out check. Metric "octave-fair": when the chart's beats are at double our tempo, our grid's
  half-beats count too.
- `segmentBeats` (`tempo.ts`): per 8 s window (1 s hop), fold sharpness at BPM states 0.6x-1.6x of the global tempo
  (0.5% apart); Viterbi with a jump cost, a small cost for a <= 1% step (ritardando as a staircase) and a prior
  around the global tempo. Sections shorter than 10 s merge into a neighbour; a section in another tempo must fit its
  part of the track >= 20% better than the global tempo, the whole result >= 8% better than the constant grid. Each
  section gets its own refined period and phase; the switch beat maximizes onset energy on both grids. The drift
  follower then runs on top of the section grid (its smoothing does not cross a tempo change).
- Beats within +-30 ms (octave-fair): tempo-change songs 65.2% -> 75.1%, held-out set 69.5% -> 78.8%, drifting songs
  66.6% -> 71.0%, constant songs 88.8% -> 88.8%. "Tonkatsu DJ Agetarou" 36 -> 100 (sections 106/102/108/101/120 as
  in the chart), "From the New World" 42 -> 97, "Sonic 4 medley" 30 -> 90.
- Left: bars that straddle a tempo change get an in-between BPM; downbeats after a change are often off.
