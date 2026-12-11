# Baseline Design — STEP_08

**Date:** 2026-06-17  
**Prerequisites:** STEP_02, STEP_06 (`unified.jsonl`), STEP_07 (audio)  
**Implementation (future):** `workspace/baseline_chart.py` — **not built in this step**

## Objective

Define a **non-neural floor** for audio→chart generation, aligned with the **cascade** goal (Easy → Normal → Hard → Oni), plus an evaluation protocol to justify moving to deep learning in STEP_09.

---

## 1. Problem framing

### Input

| Mode | Inputs | Use in baseline |
|------|--------|-----------------|
| **B0 (minimal)** | Audio waveform only | Ablation — hardest fair comparison |
| **B1 (recommended)** | Audio + **BPM** + **offset** from metadata | Beat grid from BPM; align onsets to grid |
| B2 (oracle) | Audio + BPM + offset + **ground-truth Easy** | Upper bound for cascade stages 2–4 only |

**Decision:** Primary baseline **B1** — same metadata available at inference (BPM/offset estimatable via beat tracking if needed; for eval use ground-truth from unified record to isolate chart-generation quality).

Audio load: 22050 Hz mono, offset padding per STEP_07 (`t' = t + max(0, -offset)`).

### Output

| Field | Baseline v0 |
|-------|-------------|
| Difficulties | **Easy, Normal, Hard, Oni** (cascade) |
| Note types | **DON, KA** only (collapse `DON_BIG`→DON, `KA_BIG`→KA; ignore rolls/balloons/hidden) |
| Time | Seconds (float), snapped to **1/4-beat grid** |
| Format | Same event list as `unified.jsonl` |

Rolls (`5–9`), balloons, 2P notes, GOGO — **out of scope** for baseline.

### Evaluation target

Compare predicted vs `workspace/data/unified.jsonl` on **`split.json` val set (251 songs)**.

Ground truth preprocessing for metrics:

- Collapse big types: `DON_BIG`/`DON_2P` → `DON`, `KA_BIG`/`KA_2P` → `KA`
- Drop `ROLL_*`, `BALLOON_*`, `HIDDEN`
- Apply same offset padding as predictions

---

## 2. Baseline approach

Three tiers (implement in order; each must beat the previous on val metrics).

### Tier 1 — `BeatGrid` (simplest floor)

**Idea:** DDC-style placement — if it’s on the beat grid, it’s a note.

```
onsets = every 1/4 beat from t=0 to song_end
         (beat_period = 60/BPM, grid = beat_period/4)
type   = DON everywhere
density = subsample grid by difficulty target NPS
```

| Difficulty | Target NPS (median from STEP_04) | Subsample rule |
|------------|----------------------------------:|----------------|
| Easy | 1.35 | keep 1 of every ~4 grid slots (≈1 note/beat) |
| Normal | 1.93 | keep 1 of every ~3 |
| Hard | 3.17 | keep 2 of every ~3 |
| Oni | 4.71 | keep all grid slots up to cap |

Subsample: deterministic — score each slot by **onset strength** at that time (librosa `onset_strength`), keep top-k per window to hit target NPS.

**BPM/offset:** BPM from metadata; phase anchor: first beat at `t = max(0, -offset)` after padding.

**Libraries:** `librosa`, `numpy`, `soundfile` (no madmom required).

### Tier 2 — `OnsetSnap` (recommended primary baseline)

**Idea:** Detect onsets from audio, snap to 1/4-beat grid, assign don/ka heuristically, cap density per difficulty.

**Pipeline:**

```
1. Load audio (22050 mono, offset-pad)
2. onset_envelope = librosa.onset.onset_strength(y, sr=22050)
3. peak_pick → candidate times
4. Snap each candidate to nearest 1/4-beat grid (BPM metadata)
5. Merge candidates within 30ms
6. Assign type:
     spectral_centroid(f) > median → KA else DON
     (optional: alternate if last 2 were same type)
7. Density filter per difficulty:
     target_nps = {Easy:1.35, Normal:1.93, Hard:3.17, Oni:4.71}
     if nps > target: keep strongest onsets (by onset strength)
8. Output event list
```

**Variable BPM:** Tier 2 **fails** on 35% of dataset with `#BPMCHANGE`. Flag `has_bpmchange=true` → fall back to Tier 1 local BPM from librosa `beat_track` (tempo estimate per 8-bar window) or skip in baseline eval subset.

### Tier 3 — `CascadeOnset` (matches project goal)

**Idea:** Generate difficulties sequentially; higher diffs **supersede** lower (mimics human charts).

```
Easy   = OnsetSnap(audio, target_nps=1.35)
Normal = Easy ∪ OnsetSnap(audio, target_nps=1.93, min_time_gap=Easy_times)
         then prune: keep Normal if onset_strength high OR slot not in Easy
Hard   = Normal ∪ OnsetSnap(..., target_nps=3.17)
Oni    = Hard  ∪ OnsetSnap(..., target_nps=4.71)
```

**Invariant enforced:** `times(Easy) ⊂ times(Normal) ⊂ times(Hard) ⊂ times(Oni)` (within 25ms).

**KA assignment:** same centroid rule; when adding a note to higher diff, inherit type from nearest Easy note if within 25ms else heuristic.

This is the baseline the **neural cascade must beat** on overlap + onset metrics.

### Beat / onset method summary

| Component | Choice | Fallback |
|-----------|--------|----------|
| Beat period | `60/BPM` from metadata | `librosa.beat.beat_track` |
| Onset detection | `librosa.onset.onset_strength` + `librosa.util.peak_pick` | energy peaks |
| Grid | 1/4 beat (TaikoMapper snap) | — |
| don/ka | spectral centroid vs track median | alternate don/ka |

**madmom:** optional upgrade path (`RNNBeatProcessor`) if librosa beat weak on val — not required for v0 (Windows install weight).

---

## 3. Evaluation protocol

### Dataset

- **Eval:** `split.json` → `val_ids` (251 songs)
- **Exclude:** 16 `chart_over_audio` ids from STEP_07
- **Optional subset:** `has_bpmchange=false` only (~1780 songs) for fair Tier 2 comparison

### Metrics (per difficulty + macro avg)

| Metric | Definition | Tolerance |
|--------|------------|-----------|
| **Onset F1** | Match pred↔GT events on collapsed DON/KA | ±**25 ms** |
| **Onset F1 (type-agnostic)** | Match ignoring type | ±25 ms |
| **Type accuracy** | Correct DON/KA among matched onsets | — |
| **NPS error** | `\|pred_nps - gt_nps\| / gt_nps` | — |
| **Cascade inclusion** | % GT Easy times matched in pred Normal (and N→H, H→O) | ±25 ms |
| **False extension** | % pred Normal times not in GT Normal (overfill) | ±25 ms |

### Aggregation

- Report **macro mean** over Easy/Normal/Hard/Oni on val
- Report **per-pack** breakdown (01 Pop, 09 Namco, …) to catch genre failure
- **Primary score for go/no-go:** macro **Onset F1 (type-agnostic)** on **Normal** (middle cascade step)

### Success thresholds (baseline)

| Tier | Expected Onset F1 (Normal, val) |
|------|----------------------------------:|
| BeatGrid | 0.15 – 0.25 |
| OnsetSnap | 0.25 – 0.40 |
| CascadeOnset | 0.30 – 0.45 |

Neural target in STEP_09: **>0.50** Onset F1 Normal on val after training (ambitious but achievable per TaikoMapper / DDC literature).

### Player-facing proxy (optional, manual)

- 10 val songs → export `.tja` via writer (STEP_05 reverse) → play in Taiko simulator
- Subjective: “playable?” yes/no — not blocking for go/no-go

---

## 4. Implementation plan

### `workspace/baseline_chart.py` (outline)

```python
# CLI: python baseline_chart.py --song-id "01 Pop/foo" --tier onset|cascade|beat
#      python baseline_chart.py --eval val --tier cascade --out reports/baseline_eval.json

load_audio(path, offset) -> np.ndarray
build_beat_grid(bpm, offset, duration, div=4) -> np.ndarray
detect_onsets(y, sr) -> np.ndarray
snap_to_grid(times, grid) -> np.ndarray
assign_types(y, sr, times) -> list[Literal["DON","KA"]]
apply_density(times, types, target_nps) -> ...
cascade_generate(audio, bpm, offset, tier="cascade") -> dict[str, list[Event]]
evaluate(pred, gt, tolerance_ms=25) -> dict
main_eval(val_ids from split.json)
```

### Dependencies

```
numpy
soundfile
librosa>=0.10
# optional: madmom (beat upgrade)
```

`mutagen` already used for duration; reuse `dataset_builder` / unified schema loaders.

### Runtime estimate

| Scope | Tier | Time (CPU) |
|-------|------|------------|
| 1 song (~120s) | OnsetSnap | ~2–5 s |
| Val 251 songs | OnsetSnap | ~15–25 min |
| Full 2737 | Cascade eval | ~2–3 h |

GPU not required.

### Outputs

- `reports/baseline_eval.json` — per-song metrics
- `reports/baseline_summary.md` — aggregate table (after implementation run)

---

## 5. Risks and failure modes

| Risk | Impact | Mitigation |
|------|--------|------------|
| Variable BPM (`#BPMCHANGE`, 35%) | Grid drift, missed onsets | `beat_track` local tempo; eval on fixed-BPM subset |
| Negative offset / pre-roll | Notes before audio | Offset padding (STEP_07) |
| Long instrumental tails | False onsets in silence | Energy gate: skip if RMS < threshold |
| Medley / chart>audio (16 songs) | Broken GT | Exclude list |
| Vocal-heavy vs drum-heavy | Wrong onset peaks | Genre-specific thresholds; pack breakdown |
| don/ka heuristic | ~60/40 GT ratio (STEP_04) | Type accuracy expected low (~50–60%) even if onsets ok |

### What baseline cannot do (neural must)

- Human **patterning** (1-2, rolls, intentional gaps)
- **Rolls / balloons / finishers**
- **Difficulty-specific rewrites** (same slot different type per diff)
- **GOGO** sections
- Long-range **musical structure** (breakdowns, bridges)

Expect baseline Onset F1 **<0.45**; pattern similarity near zero. That gap is the ML value prop.

---

## 6. Go / no-go for neural approach

| Criterion | Status |
|-----------|--------|
| Paired audio+charts exist | ✅ 2737 songs |
| Parser + unified schema | ✅ STEP_05–06 |
| Audio feasible | ✅ STEP_07 |
| Baseline definable | ✅ this doc |
| Baseline expected weak on patterns | ✅ by design |
| Cascade supervision exists | ✅ 89% full quad, 95% ms overlap |

### Decision: **GO** for neural (pending STEP_09 plan + human sign-off)

**Justification:**

1. Dataset scale (~2.7k songs, 3.3M events) sufficient for supervised learning.
2. Non-neural ceiling is low on onset F1 and near-zero on patterning — room for ML.
3. Cascade labels pre-aligned (STEP_05/06) — user’s architecture is data-supported.
4. Baseline provides reproducible metrics to prove improvement.

**Conditions before training code:**

- STEP_09 training plan approved
- Implement `baseline_chart.py` + val eval (recommended pre-train sanity check)
- Exclude 16 overrun songs; apply offset padding in DataLoader

---

## 7. Relation to neural cascade (STEP_09 preview)

| Baseline (CascadeOnset) | Neural cascade |
|-------------------------|----------------|
| Onset strength peaks | Mel encoder |
| NPS subsample rules | Learned density |
| Centroid → don/ka | Learned type head |
| Set union for higher diff | Decoder conditioned on prior diff tokens |
| Fixed 25ms snap | Learned timing (±quantize loss) |

Neural model should beat baseline on **Onset F1** and **cascade inclusion**; win on **type accuracy** and **subjective playability**.

---

## Checklist (STEP_08 requirements)

- [x] Input: audio + BPM metadata (B1 primary)
- [x] Output: DON/KA, four difficulties, cascade
- [x] Evaluation: Onset F1, NPS error, cascade inclusion
- [x] Beat/onset: librosa + 1/4 grid
- [x] Type rule: spectral centroid + alternate
- [x] Density: per-difficulty NPS targets from STEP_04
- [x] BPM/offset: metadata-driven grid + padding
- [x] Dependencies + script outline
- [x] Runtime estimates
- [x] Failure modes documented
- [x] Go/no-go for neural with justification

---

## Next step

**STEP_09** — training plan: model architecture, loss, cascade stages, compute budget, human approval gate before any training runs.
