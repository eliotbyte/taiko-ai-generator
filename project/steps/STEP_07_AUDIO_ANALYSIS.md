# STEP_07 — Audio Analysis

## Objective

Characterize audio files **for the chart-from-audio pipeline**. Skip deep analysis if STEP_02 concluded audio is unavailable or out of scope.

## Prerequisites

- STEP_01 completed (audio files inventoried)
- STEP_06 completed (know which charts have paired audio)

## Tasks

Determine:

- how many charts have usable audio pairs
- sample rates, channels, duration
- bitrate / format (mp3, ogg, wav, etc.)
- duration vs chart length alignment
- anomalies (missing, truncated, wrong file, silence)

If audio is sparse, document fallback options (MIDI-only, synthetic, external download — **do not** download without approval).

## Output

- `reports/audio_analysis.md`
- optional: `workspace/audio_inventory.py`

## Success Criteria

- Clear answer: can we train audio → chart on this dataset as-is?
- If not, gaps are quantified and mitigation options listed.
- Recommendations feed into STEP_08 and STEP_09.

## Scope

Do **only** this step. No feature extraction pipelines or model training.
