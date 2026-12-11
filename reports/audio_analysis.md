# Audio Analysis — STEP_07

**Date:** 2026-06-17  
**Script:** `workspace/audio_inventory.py` → `reports/audio_analysis_data.json`  
**Scope:** 2,737 songs in `workspace/data/unified.jsonl` (v0 training set)

## Objective

Can we train **audio → chart** on this dataset as-is? What preprocessing and alignment rules are needed?

---

## Verdict

**Yes — trainable today.** Every unified song has a readable `.ogg` pair. No silent files, no missing audio. Mixed sample rates need resampling; 16 songs have chart timestamps past audio end (exclude or fix). Negative note times (due to `OFFSET`) need a defined audio alignment policy.

---

## Coverage

| Metric | Value |
|--------|------:|
| Unified songs | 2,737 |
| Audio found | **2,737 (100%)** |
| Missing / unreadable | 0 |
| Likely silent (sampled) | 0 |

Format: **100% Ogg Vorbis** (`.ogg`), single file per song via `WAVE:`.

---

## Audio properties

### Duration

| Stat | Seconds |
|------|--------:|
| Median | 117.7 |
| Mean | 115.5 |
| P10–P90 | 88.5 – 144.6 |
| Max | 327.4 |

### Sample rate

| Hz | Songs |
|----|------:|
| 44100 | 1,908 |
| 48000 | 719 |
| 32000 | 107 |
| other | 3 |

**→ Resample all to 22050 Hz mono** at load time (TaikoMapper / Mapperatorinator convention).

### Channels

| Ch | Songs |
|----|------:|
| 2 (stereo) | 2,734 |
| 1 (mono) | 3 |

**→ Downmix to mono** (`mean(L,R)`).

### Bitrate (Vorbis nominal)

| bps | Songs |
|-----|------:|
| 256k | 1,003 |
| 160k | 968 |
| ~500k | 406 |
| other | 360 |

Quality sufficient for mel features; no re-encode needed.

---

## Chart ↔ audio alignment

Events use **seconds on the audio timeline** (`time` in unified.jsonl = parser `time_ms/1000`, includes `OFFSET`).

### Chart span vs file length

| Metric | Value |
|--------|------:|
| Median last note | 107.9 s |
| Median audio duration | 117.7 s |
| Median tail (audio − last note) | **8.0 s** |
| Songs with tail > 20 s | 91 |

Typical: ~8 s instrumental ending after final note — normal.

### Negative note times (`OFFSET`)

| Stat | Seconds |
|------|--------:|
| Median first note | **−1.78** |
| Songs with first note < 0 | 2,467 (90%) |

Expected: `OFFSET` negative → first beats occur before chart time 0 on the audio clock. Notes at `t < 0` lie **before** audio sample 0.

**Policy for training (recommend):**

1. **Audio padding:** prepend `|offset|` seconds of silence if `offset < 0`, shift all event times by `+offset` so first beat ≈ 0.
2. **Or clip:** drop events with `time < 0` (loses ~1–2 s of intro notes — worse).

Prefer **padding** for cascade fidelity.

### Chart longer than audio (anomalies)

**16 songs** where `last_note_time > audio_duration + 2s`:

| Example | Overrun |
|---------|--------:|
| `02 Anime/Oshiri Kajiri Mushi` | +222 s |
| `05 Variety/Cirno's … Anniversary` | +174 s |
| `02 Anime/Here I Am` | +117 s |

Likely medley `#NEXTSONG` / wrong `WAVE` (single track vs multi-song chart). **Exclude from v0 train** or swap audio manually.

List: `reports/audio_analysis_data.json` → `chart_over_audio_samples`.

---

## Mel spectrogram recommendations (STEP_08/09)

Based on dataset stats + prior art (TaikoMapper, Mapperatorinator, GOCT):

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `sample_rate` | **22050** | Standard MIR; resample from 44.1/48 kHz |
| `n_fft` | 2048 | ~93 ms window @ 22050 |
| `hop_length` | **512** | ~23.2 ms/frame; fine for Taiko snaps |
| `n_mels` | **80** | Mapperatorinator/osuT5 range; 128 optional |
| `fmin` / `fmax` | 20 / 11025 | Full band |
| `log` | `power_to_db` | Standard mel |

### Time ↔ frame mapping

```
frame_idx = floor(time_sec * sr / hop_length)
time_sec  = frame_idx * hop_length / sr
```

After offset padding: `t' = t + max(0, -offset)`.

### Chunking (memory)

Median song ~118 s → ~5,070 mel frames @ hop 512. Fits in GPU as full song for inference; for training consider **4–8 bar chunks** (~2–8 s) with beat-aligned windows (GOCT) or sliding 4 s windows with event labels in range.

### Cascade model inputs

| Stage | Audio | Extra conditioning |
|-------|-------|-------------------|
| Easy | mel | BPM, offset (scalar or tokens) |
| Normal | mel | Easy event sequence (embedded) |
| Hard | mel | Easy + Normal events |
| Oni | mel | Easy + Normal + Hard |

---

## Preprocessing checklist (before train)

1. Load `.ogg` → resample 22050 mono  
2. Apply offset padding (shift labels)  
3. Optional: trim to `[0, last_note + 2s]` to drop long tails  
4. Filter: exclude 16 overrun ids  
5. Compute mel; store or on-the-fly in DataLoader  

---

## Fallbacks (not needed)

| Option | Status |
|--------|--------|
| External audio download | Not required |
| MIDI-only | Not applicable |
| Synthetic audio | Not needed |

---

## Reproduce

```bash
python workspace/audio_inventory.py
```

Requires: `mutagen`, `soundfile`, `numpy`, `workspace/data/unified.jsonl`.

---

## Answers for downstream steps

| Question | Answer |
|----------|--------|
| Train audio→chart as-is? | **Yes**, 2737 pairs |
| Gaps | 16 overrun songs; mixed SR; negative times |
| Mitigation | Resample, offset pad, exclude list |
| STEP_08 baseline | Beat tracker + density on same 22050 audio |
| STEP_09 | Full-song mel + chunked training; offset policy in DataLoader |

---

## Next step

**STEP_08** — baseline design (madmom/librosa beat + periodic don, metrics vs unified events).
