# Training Plan — STEP_09 (rev 2)

**Date:** 2026-06-17 (updated after BPM eval + grid design review)  
**Status:** **APPROVED** 2026-06-18 — chart training unlocked  
**Inputs:** `workspace/data/unified.jsonl`, `split.json`, STEP_07/08, `reports/variable_bpm_eval.md`

---

## Executive summary

Train a **cascaded audio→chart** model on a **discrete beat grid** (not free-form time regression):

```
mel chunk + grid slot + context  →  {REST, DON, KA, …}   # Easy
mel + context + GT/pred Easy mask →  delta slots/types    # Normal
… cascade to Hard / Oni
```

**Primary architecture:** beat-aligned mel encoder + per-slot classifier; cascade as **set-difference** on a shared grid (exploits ~95% Easy⊂Normal overlap).

**Tempo:** train with **GT BPM timeline** (`#BPMCHANGE` segments); inference with **Beat This!** beats → local IOI per chunk (see variable BPM eval).

**Context:** local style tags (time-varying), section, position %.

**v0 scope:** full unified note types (12 + REST); **multi-head** per slot: `note_type` + `gogo` + `scroll`; no rolls/balloons dropped. **2,721** songs (2737 − 16 overrun).

**Target:** slot accuracy / Onset F1 **>0.50** on Normal (val), beat `CascadeOnset` baseline by +0.10 F1.

**Ablation:** single model + difficulty embedding (GOCT-style); event-token AR (deprecated for v0).

---

## 1. Data

### 1.1 Training example format

One **sample** = one `(song, target_difficulty, chunk)` or full song (M1 only).

```python
{
  "song_id": "01 Pop/foo",
  "audio_path": "dataset/ESE/.../song.ogg",
  "bpm_timeline": [{"start_sec": -1.714, "bpm": 160.0}, ...],  # from #BPMCHANGE
  "offset": -1.714,
  "duration_sec": 121.7,
  "has_bpmchange": false,
  "context": {
    "style_vec": [0.02, 0.81, ...],    # MusiCNN top-32 for this chunk
    "section_id": 2,                   # energy heuristic (section_chunks.jsonl)
    "position_frac": 0.42,
  },
  "target_difficulty": "Normal",
  "chunk": {
    "beat_start": 32,
    "n_beats": 8,
    "slot_indices": [...],
    "local_bpm": 160.0,
  },
  "slot_labels": [...],                # REST + 12 note types per slot
  "slot_gogo": [...],                  # 0/1 per slot
  "slot_scroll": [...],                # scroll multiplier per slot
  "condition_mask": [...],               # prior diff: 1 = slot occupied
  "condition_types": [...],            # DON/KA at occupied slots
  "target_labels": [...],              # full target diff on same slots
  "delta_labels": [...],               # Normal: target minus Easy (cascade)
}
```

Load events from `unified.jsonl`; build grid via `chart_parser.bpm_timeline_from_file` + quarter-note (or chart-native) subdivision.

### 1.2 Filters (training pool)

| Rule | Count impact |
|------|--------------|
| In `unified.jsonl` | 2737 |
| Exclude `chart_over_audio` (16 ids) | **2721** |
| `split.json` train/val only | 2721 |
| Optional ablation: `has_bpmchange=false` | ~1765 |

Create `workspace/data/excluded_overrun.json` at train setup.

### 1.3 What the model sees from audio (not “just volume”)

All features are **beat-aligned** (same grid as chart slots). Raw waveform is not fed directly.

**Per-slot local patch (~100–150 ms around slot time):**

| Feature | Dim | What it encodes |
|---------|-----|-----------------|
| **Log-mel** | 80 | timbre, drums vs vocals, spectral texture |
| **Chroma (CQT)** | 12 | harmony / pitch class — “rock chords” vs “classical” |
| **Onset strength** | 1 | rhythmic salience — should there be a hit here? |
| **Spectral centroid** | 1 | brightness (cymbal/ka vs bass/don) |
| **Spectral flux** | 1 | transient sharpness |
| **RMS** | 1 | loudness — **one channel only**, not sufficient alone |

**Per-chunk context (8 beats, current window):**

| Feature | Dim | Role |
|---------|-----|------|
| **Chunk mel summary** | 128–256 | CNN/MLP pool over full chunk |
| **Beat-synced onset curve** | 8–32 | rhythm pattern in the bar |
| **Beat-synced chroma** | 8×12 or pooled | harmonic context of the phrase |
| **Local BPM / IOI** | 1 | tempo of this window |
| **position_frac** | 1 | where we are in the song [0,1] |
| **Local style vector** | 32–64 | see §1.7 — **time-varying**, not one tag per track |
| **Section id** | embed | intro / verse / chorus / … (§1.7) |
| **Cascade mask + types** | per slot | prior difficulty (train: GT) |

**Cross-chunk temporal context (v0.1):**

```
[prev_chunk_summary | current_chunk | next_chunk_summary]
  → 1–2 Transformer layers OR 3-chunk conv encoder
```

The chart model needs **prev/next** because don/ka patterns span 2–4 bars (fills, call-response). v0 can start with **current chunk only** + `position_frac`; add ±1 chunk context in M2 if slot acc plateaus.

**Optional frozen encoder (v1):**

- **PANNs** or **MERT** slice per chunk → 512-d proj → 64-d  
- Not required for M1; mel+chroma+onset is enough to beat baseline.

**Train vs inference:** same feature extractors. Only BPM timeline and offset differ (GT vs estimated).

### 1.3b Metadata conditioning (non-audio)

| Feature | Train | Inference |
|---------|-------|-------------|
| **Local BPM** | GT `#BPMCHANGE` segment | Beat This! → IOI per chunk |
| **Offset** | GT `.tja` | **offset model** (§1.8) — separate preprocessor |
| **Cascade mask** | GT prior diff | predicted prior diff |
| **position_frac** | computed | computed |
| **section + local style** | offline cache | same offline pipeline on new audio |

**Offset padding (after offset known):**

```python
pad = max(0.0, -offset)
t_padded = t_chart + pad
# prepend pad seconds silence to audio; grid + mel aligned on padded timeline
```

### 1.4 Output representation — **grid (primary)**

Taiko charts are **discrete slots** on a tempo grid. The model does **not** predict continuous time.

Per grid slot `i`:

```
label_i ∈ {REST, DON, KA, DON_BIG, KA_BIG, ROLL_START, ROLL_BIG_START,
           BALLOON_START, ROLL_END, BALLOON_BIG_START, DON_2P, KA_2P, HIDDEN}
```

**Auxiliary per slot (chart state, not note classes):**

```
gogo_i ∈ {0, 1}           # derived from #GOGOSTART/#GOGOEND at export
scroll_i ∈ ℝ+             # bucketed {0.5, 1.0, 1.5, 2.0, …} or regression
```

Export `.tja`: diff consecutive `gogo`/`scroll` slot states → insert `#GOGOSTART`, `#SCROLL` lines.

Grid construction:

1. Walk BPM timeline from parser (`BpmSegment` list).
2. Emit quarter-note slots (v0) or chart-native subdivision (v0.1 — matches `.tja` measure chars).
3. Map each `NoteEvent` to nearest slot → label.
4. Chunk training: windows of **8 beats** (variable BPM eval showed IOI local BPM works).

**Cascade (set-difference):**

| Stage | Target | Loss on |
|-------|--------|---------|
| Easy | `label` per slot | all slots (weighted CE) |
| Normal+ | `delta = label \ condition` | slots where Easy=REST or type changes; optional aux on full label |

Teacher forcing: **GT** prior mask during train. Milestone 3+: 50% scheduled sampling with predicted Easy mask.

**Deprecated for v0:** autoregressive `TIME_Δ` + event tokens (harder, timing drift). Revisit only if grid fails on long medleys.

### 1.5 Train / val / test split

| Set | Songs |
|-----|------:|
| Train | ~2475 |
| Val | ~246 |

Split by **song id**; all 4 diffs stay together. No test holdout v0.

### 1.6 Augmentation

| Aug | Apply? | Notes |
|-----|--------|-------|
| Pitch shift ±2 st (p=0.3) | Yes | labels unchanged |
| Gaussian noise on mel (p=0.2) | Yes | |
| Slot jitter ±20–50 ms (p=0.3) | Yes | re-snap to grid; robustness for beat tracker |
| BPM conditioning dropout (p=0.15) | Yes | don’t overfit metadata |
| Offset jitter ±100 ms (p=0.1) | Yes | simulates inference offset error |
| Time stretch | No v0 | needs grid resync |
| Chart / mask dropout on condition | No | breaks cascade semantics |

### 1.7 Local style & structure (NOT pack categories)

`01 Pop` / `02 Anime` are **dataset folders**, not musical genre. Do **not** use `pack` as genre embedding.

**What we want:** time-varying “what does this *moment* sound like” — rock guitars here, orchestral swell there, EDM drop later.

**Offline preprocess** → `workspace/data/audio_context.npz` or `.jsonl` per song, per frame or per beat:

| Source | Output | Resolution |
|--------|--------|------------|
| **Essentia MusiCNN** (MSD) | `style_top32` | ~1 s hop → pool per 8-beat chunk (`genre_chunks.jsonl`) |
| **Energy heuristic** | `section` / `section_id` | RMS per chunk (`section_chunks.jsonl`) |
| **Chroma + MFCC** (librosa) | cheap harmonic/timbre proxy | beat-synced at train time (on-the-fly) |

Per chunk store:

```python
style_vec = softmax_tags[:32]   # e.g. rock, metal, classical, electronic, …
section_id ∈ {intro, verse, chorus, bridge, climax, outro, other}
position_frac
```

**Section** (structural, not genre):

| Method | Notes |
|--------|-------|
| **Energy heuristic** | **M2 default** — `build_section_chunks.py` |
| **all-in-one** | M3 upgrade if section F1 weak |

Genre and section are **different**: section = “where in the song form”; style_vec = “what instruments/mood right now”. A chorus can go from pop vocals to rock bridge.

Model: `Linear(style_vec) + Embedding(section_id)` → concat to slot/chunk features. Train and inference use the **same** offline extractor on the uploaded file.

### 1.8 Offset — dedicated preprocessor (inference-critical)

**Semantics:** `OFFSET` is the audio time of **chart beat-zero** — the anchor of the measure grid. Negative ⇒ chart starts before the “playable” hits; intro plays with **no notes** (e.g. `24karats`: OFFSET=-6.02, first notes much later).

Dataset (unified): median offset **-1.96 s** (p10 **-4.1**, p90 **-1.2**). `offset` correlates with first-note time (r≈0.64) but **is not the same** — you cannot copy first onset as offset.

**Train chart model:** GT offset always.

**Inference:** separate **`offset_predictor`** — same tier as Beat This!, runs **before** chart model.

#### Pipeline (inference)

```
audio
  → Beat This! (beats, downbeats)     # already solved
  → offset_predictor(audio, beats) → offset_sec
  → pad = max(0, -offset); align mel/grid
  → chart model (grid slots)
```

#### Offset predictor — **heuristics only** (CNN abandoned, Jun 2026)

**Eval result (val, 249 songs):** mel CNN did **not** beat `first_onset` (median AE 0.27s vs 0.24s). Training artifacts removed.

| Method | Median AE | <=250ms |
|--------|----------:|--------:|
| **first_onset** (default) | **0.24s** | **50%** |
| beat_this_downbeat | 0.66s | 45% |
| beat_this_phase | 1.66s | 20% |

**A. ~~Supervised regressor~~ — dropped**

~~Train small CNN on mel[0:30s]~~ — no gain over librosa onset; do not retrain.

**B. Heuristics (primary at inference)**

- `first_onset` — first strong onset in onset envelope → `offset = -t`
- `beat_this_downbeat` — `offset = -t` of first Beat This! downbeat
- optional `phase_search` around first_onset (librosa BPM)

**C. User override**

- UI slider ±0.5 s — always expose; mappers do this manually today

**Robustness:** chart training uses **offset jitter ±100–200 ms** so chart model tolerates predictor error.

**Eval before M3:** `workspace/offset_eval.py` — GT vs predicted offset on val, report MAE and impact on slot F1.

**Not used for offset:** `DEMOSTART` (preview start in UI, not grid anchor). `pack` path.

---

## 2. Model

### 2.1 Architecture — **Cascade Grid Model** (primary)

```
Chunk mel (B, T_mel, 80)
  → Conv2d / small Conformer encoder → (B, D)

Per-slot (B, S slots in chunk):
  note_logits (B, S, 13)     # REST + 12 unified types
  gogo_logits (B, S, 2)
  scroll_logits (B, S, n_scroll_buckets)
  slot_embed(beat_idx, subdiv, position_frac, local_bpm_norm)
  + section_embed + style_proj(style_vec)
  + [condition_mask, condition_type_embed]   # cascade

Stage: shared trunk + STAGE_EMBED(Easy/Normal/Hard/Oni)
Normal+: second head for delta (add note? type?) optional
```

~**5–12M** params. Smaller than event AR.

| # | Name | Role |
|---|------|------|
| **A** | **Cascade Grid** (primary) | above |
| B | Single model + diff embed | ablation |
| C | Event token AR | deprecated v0 |

### 2.2 Why grid over baseline

| Baseline limit | Grid model |
|----------------|------------|
| Onset snap only | learns don/ka timbre |
| Fixed NPS subsample | learns density per diff + section |
| No cascade structure | mask + delta models 95% overlap |
| Weak variable BPM | beat chunks + local IOI |

### 2.3 Loss

**Easy / full-grid head:**

```
L_note = CE(note; weight by class freq — rare types upweighted)
L_gogo = CE(gogo)
L_scroll = CE(scroll buckets) or SmoothL1
L_total = L_note + λ_gogo·L_gogo + λ_scroll·L_scroll
```

**Cascade (Normal+):**

```
L_delta = CE on slots where GT_delta ≠ REST
L_full = optional CE on all slots (λ_full=0.3)
L_total = L_easy + L_normal + L_hard + L_oni
```

**Auxiliary (v1):** section CE, NPS L1 per chunk.

### 2.4 Sequence length

| Item | Value |
|------|-------|
| Chunk | 8 beats × subdiv (4) = **32 slots** typical |
| Mel frames per chunk | ~2–4 s → ~40–80 frames |
| Full song | stitch chunks at inference; train chunked only |

---

## 3. Infrastructure

(Unchanged from rev 1 — PyTorch 2.x, 8–16 GB VRAM, chunked train.)

```
workspace/
  train/
    dataset.py
    model.py            # CascadeGridModel
    train.py
    eval.py
    inference.py
    export_tja.py
  preprocess/
    beat_track.py       # Beat This! wrapper
    offset_predictor.py # supervised offset model (§1.8)
    audio_context.py    # PANNs/chroma/sections offline
    offset_eval.py
  baseline_chart.py
```

**Precompute (recommended):**

- `workspace/data/context.jsonl` — section, genre_tag per song
- optional mel `.pt` cache

---

## 4. Evaluation

| Metric | Priority |
|--------|----------|
| **Slot accuracy** (exact grid match) | ★★★ |
| **Onset F1** (±25 ms, type-agnostic) | ★★★ |
| **Onset F1** DON/KA | ★★★ |
| Cascade inclusion Easy⊂Pred_Normal | ★★★ |
| NPS MAE per diff | ★★ |
| Offset sensitivity (±100/200 ms) | ★★ (inference) |

**Success gates:**

| Stage | Gate |
|-------|------|
| M1 | >95% slot acc on 1 song (memorize) |
| M2 | val Normal onset F1 >0.35 |
| M3 | val F1 **>0.50**, beat baseline +0.10 |

---

## 5. Milestones

### M0 — Offset predictor (before chart train)

- [x] `offset_eval.py` on val — first_onset median 0.24s (50% <=250ms)
- [x] ~~`offset_predictor.py` trained~~ — **abandoned**; use `preprocess/offset_predict.py` heuristics
- [x] ~~Ablate regressor~~ — **cancelled** (CNN no gain)

### M1 — Overfit one song

- [ ] `dataset.py`: grid labels + 8-beat chunks + GT offset/BPM timeline
- [ ] **All three heads** from day one: note_type + gogo + scroll
- [ ] Easy only, weighted CE
- [ ] Plot slots vs GT

### M2 — 50 songs + baseline

- [ ] Cascade teacher forcing (GT masks)
- [ ] Join `genre_chunks.jsonl` + `section_chunks.jsonl` for context
- [ ] `baseline_chart.py` comparison

### M3 — Full train

- [ ] Full train_ids; context.jsonl if ready
- [ ] Scheduled sampling 50% pred mask (Normal+)
- [ ] Variable BPM: full set with GT timeline (not filtered)

### M4 — Inference pipeline

- [ ] `inference.py`: Beat This! → IOI → grid
- [ ] Offset estimator + user override
- [ ] Export multi-COURSE `.tja`

---

## 6. Inference stack (summary)

```
audio.ogg
  → mono 22050
  → Beat This! → beats[], downbeats[]
  → offset_predictor(audio, beats) → offset_sec  (+ UI tweak)
  → pad audio; build BPM segments from IOI
  → audio_context: style_vec + section per chunk (offline)
  → for each 8-beat chunk:
        mel + chroma + onset + style + section + position
        (+ prev/next chunk context in v0.1)
        → Easy slots → Normal delta → Hard → Oni
  → merge → .tja
```

---

## 7. Risks

| Risk | Mitigation |
|------|------------|
| Offset wrong at inference | jitter train; UI slider; report sensitivity |
| Section labels noisy | style_vec + position; weak section OK |
| Cascade error propagation | delta loss; scheduled sampling |
| Variable BPM | GT train; Beat This! inference (IOI MAE ~3.8 BPM) |
| Grid too coarse (quarter only) | v0.1 chart-native subdiv |

---

## 8. Open questions

1. Quarter-note grid vs chart-native slots for M1? → **quarter M1**, native M2 if misalignment >5%
2. Section: all-in-one vs energy heuristic first? → **energy M2** (`section_chunks.jsonl`), all-in-one M3
3. Local style: PANNs vs MusiCNN? → **MusiCNN top-32** (`genre_chunks.jsonl`)
4. Offset: regressor vs heuristics? → **first_onset default**; CNN cancelled
5. Note types v0? → **full 12 unified types + REST** (no collapse)
6. Chart commands? → **gogo + scroll as per-slot heads**; BPMCHANGE via Beat This at inference

---

## 9. Human sign-off

| Item | Status |
|------|--------|
| Research steps 01–09 | ✅ |
| Training plan rev 2 reviewed | ✅ **2026-06-18** |
| Permission to write `workspace/train/*` | ✅ |
| Permission to run GPU training | ✅ |

**Approved with changes:**

- Cascade grid; full slot labels (REST + all 12 unified note types)
- Multi-head per slot: `note_type` + `gogo` + `scroll` (from M1)
- Export: derive `#GOGOSTART` / `#SCROLL` from per-slot state diffs
- Style: MusiCNN top-32 (`genre_chunks.jsonl`)
- Section: energy heuristic (`section_chunks.jsonl`)
- Offset: `first_onset` heuristics only (no CNN)
- Grid: quarter-note M1; chart-native M2 if misalignment >5%
- Pool: 2721 songs (exclude 16 overrun)
- BPMCHANGE: GT at train, Beat This at inference (not chart-model head)

---

## References

- `reports/variable_bpm_eval.md` — Beat This! / IOI BPM
- `reports/baseline_design.md` — CascadeOnset floor
- `reports/audio_analysis.md` — offset padding
- `workspace/chart_parser.py` — `bpm_timeline_from_file`, `BpmSegment`
