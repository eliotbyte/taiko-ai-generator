# PROJECT_STATE.md

**Updated:** 2026-12-13

## Current status

| Field | Value |
|-------|-------|
| Phase | Steps 3–4 of [`PLAN_2026-12.md`](PLAN_2026-12.md): the base model works, now improving chart quality |
| Data | Note timing is correct (OFFSET sign and mid-measure commands fixed); lossless format `tickchart` (12 ticks per beat, 10 classes) |
| Best model | `workspace/train/outputs/slotnet/cascade-v1/best.pt` (13.4M, mel only): `kd-v1` fine-tuned with the next harder course's chart, gogo and the Ura course as inputs (frozen audio encoder). Course cascade from audio: holdout decoded F1 0.720 (default style), same as `kd-v1` independent (0.721); courses nested 97–99.7% (GT 93–96%). Song metadata: `workspace/train/outputs/meta/meta-v1/best.pt` (`slotnet/meta.py`). Both run in the browser: `player/generate.html` |
| Charts | `workspace/train/outputs/slotnet/golden/` — 51 holdout songs, GT vs pred, view in `player/` |
| Next action | Weak spots of the web generator: beat phase / downbeat (half-beat errors), tempo drift and sections in other tempos are tracked (beats within 30 ms: ~75% on tempo-change songs vs ~89% on constant ones); downbeats after a tempo change are often off, genre (holdout accuracy 35%), Ura detection (AUC 0.54); publish on GitHub Pages (needs the weights in public) |

## How it works

```
TJA ──chart_parser──> measures ──tickchart──> grid of 48 ticks per whole note per course (10 classes)
audio ──librosa──> log-mel 80 × 10 ms;  MERT-v1-95M layers 4 and 8 (frozen, 75 Hz)
         │
SlotNet: 2D-CNN over mel → frame feature at each tick (±20 ms) + MERT ±1 frame + position in beat,
         beat in measure, BPM, course, LEVEL, chart style, known labels (MASK) → Transformer over
         ticks → presence + type (9 classes)
         │
Generation: one "where" pass (threshold calibrated to the expected note count per beat-position
            group), then 8 "which" iterations (MaskGIT: most confident decisions committed first);
            post-processing: valid rolls, no adjacent-tick hits, KA / big / balloon shares
         │
tickchart.to_tja → .tja (same tempo map as the song)
```

## Splits

| Split | Count | Source |
|-------|------:|--------|
| Train | 2406 songs / 9333 courses | `slotnet.dataset.select(rows, "train")`, holdout excluded |
| Val | 237 / 925 (evaluated on 60 songs) | `split == "val"` |
| Holdout | 51 / 193 | `workspace/data/test_holdout.json`, never in train |
| Excluded | ~180 songs with z<0.8, ~30 courses (round trip / notes off the grid) | `slotnet.dataset.Z_MIN`, `course_ok` |

## Code

| Path | Role |
|------|------|
| `workspace/chart_parser.py` | TJA → events; times on the audio timeline (first measure at −OFFSET) |
| `workspace/tickchart.py` | lossless format: tick grid over the course's measures, written back to TJA (`to_tja`) |
| `workspace/slotnet/` | `cache.py` (mel + grids), `mert*.py`, `drums*.py`, `dataset.py`, `net.py`, `train.py`, `evaluate.py`, `eval_ckpt.py`, `error_analysis.py`, `generate.py`, `export_onnx.py` |
| `workspace/tempo.py`, `eval_tempo.py` | BPM / phase / downbeat from audio (for songs without a TJA) |
| `workspace/check_alignment.py`, `check_tickchart.py` | data gates |
| `player/` | GT vs pred in the browser: `npm --prefix player run dev` → http://localhost:5173 |

Training runs only in Docker: `docker compose run --rm train-gpu python workspace/slotnet/train.py ...`

History: [`FLIGHT_LOG.md`](FLIGHT_LOG.md). Scripts write their reports to `reports/` (not tracked).
