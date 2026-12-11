# Variable BPM Evaluation

**Script:** `workspace/variable_bpm_eval.py`
**Data:** `reports/variable_bpm_eval_data.json`

## Method

- **Ground truth:** `#BPMCHANGE` timeline from `.tja`.
- **Audio:** mono 22050 Hz, front-padded for negative `OFFSET`.
- **Chunk BPM:** `rhythm.tempo` / aubio tempo on 8-beat GT windows.
- **Chunk IOI BPM:** `60 / median(IOI)` from detected beats in chunk (inference-style).
- **beat_this:** [Beat This!](https://arxiv.org/abs/2407.21658) transformer (`dbn=False`).
- **Beat match tolerance:** ±50 ms vs quarter-note GT grid.

**Backends:** aubio, beat_this, librosa

## Backend comparison

| Backend | Segment BPM MAE | Chunk BPM MAE | Chunk IOI BPM MAE | Beat F1 | Beat recall |
|---------|----------------:|--------------:|------------------:|--------:|------------:|
| aubio | 17.963 | 14.273 | 18.872 | 0.144 | 0.101 |
| beat_this | 13.75 | 17.297 | 3.854 | 0.032 | 0.02 |
| librosa | 16.302 | 17.925 | 3.808 | 0.14 | 0.121 |

## Summary

| | Value |
|--|------:|
| Songs with `#BPMCHANGE` | 925 |
| Evaluated (this run) | 913 |
| Pool size | 913 |
| Song-level errors | 2 |

## Notes

- **madmom** requires separate install (often fails on Windows/Python 3.12).
- **Chunk IOI BPM** = what you'd use at inference: beats → local tempo, no spectral tempo.
- Beat F1 vs synthetic quarter grid; low on dense/medley charts is expected.

### Worst 5 — aubio (chunk IOI BPM MAE)

| Song | IOI MAE | Beat F1 |
|------|--------:|--------:|
| 09 Namco Original/Jatetsu | 102.07503540104523 | 0.1327 |
| 09 Namco Original/LΔchesis | 99.08798084697926 | 0.2363 |
| 09 Namco Original/Emma | 91.1183489243732 | 0.2051 |
| 09 Namco Original/Mata Saitama 2000 | 78.35719220994409 | 0.1695 |
| 09 Namco Original/Destination 2F29 | 76.46883929725814 | 0.2197 |

### Worst 5 — beat_this (chunk IOI BPM MAE)

| Song | IOI MAE | Beat F1 |
|------|--------:|--------:|
| 02 Anime/Jinsei no Merry-go-round | 57.18883748524911 | 0.2032 |
| 09 Namco Original/Bachi! Muchi! Muscle Kingdom | 56.5033933973707 | 0.1099 |
| 09 Namco Original/2354 Prelude for The Journey of Sunlight | 43.395498365711816 | 0.0982 |
| 09 Namco Original/Jotei ～Imbiratuula～ | 38.81042274807552 | 0.1405 |
| 01 Pop/Tamamono | 36.34146341463409 | 0.0 |

### Worst 5 — librosa (chunk IOI BPM MAE)

| Song | IOI MAE | Beat F1 |
|------|--------:|--------:|
| 09 Namco Original/LΔchesis | 117.7264272874875 | 0.1066 |
| 09 Namco Original/Emma | 113.67137289373267 | 0.0655 |
| 09 Namco Original/Unlimited Games | 98.51991920256243 | 0.1416 |
| 09 Namco Original/Dragon of Divinity Shinryu | 98.18794522683511 | 0.1884 |
| 09 Namco Original/poxei DOON | 95.56132852501797 | 0.1894 |

