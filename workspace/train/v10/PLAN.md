# v10 — experiment harness (slot classifier)

## Цель

Один train entrypoint + `ExperimentConfig` → ablation grid без переписывания кода.

Открытые вопросы **только экспериментами**:

| ID | Flag | Values |
|---|---|---|
| E1 | `audio_tower` | `mel` (A0) / `mert` (A1) |
| E2 | `time_bias` | false / true |
| E3 | `n_decoder_layers` | 2 / 4 / 6 |
| E4 | `n_cross_layers` | 1 / 4 |
| E5 | `n_classes` | 3 (v01) / 9 (v04) / 13 |
| E6 | `stages` | Normal only / all 4 |

## Фазы (порядок обязателен)

### P0 — Smoke (сейчас)

- [x] `config.py`, `slot_encoder.py`, `model.py`, `dataset.py`
- [x] `train_smoke.py` — overfit 1 song, mel tower, 3-class Normal
- Критерий: loss ↓, train acc >95% за <5 min

### P1 — Eval harness

- [x] `train.py` — M3 song split, holdout, golden F1 (reuse `train_m5.py` patterns)
- [x] `eval.py` — macro-F1 w/o REST, per-stage
- [x] Fixed seed + `outputs/v10/<run_id>/config.json`

### P2 — MERT cache

- [x] `warm_mert_cache.py` — offline stitch tape per song
- [x] Parallel `cache/mert/<song_id>.npz`
- [x] Dataset flag `audio_tower=mert`

### P3 — Ablation sweeps

- [ ] `sweep.py` or shell grid over E1–E6
- [ ] WandB optional; минимум — CSV `results.csv`

### P4 — Inference

- [ ] `inference/pipeline_v10.py` — chunk stitch + TJA export

## Параллелизация агентами (после P0 green)

| Agent | Задача | Зависит от |
|---|---|---|
| A | `warm_mert_cache.py` + stitch | P0 |
| B | `train.py` + eval integration | P0 |
| C | Enrich grid: `beat_in_measure`, BPM in cache v2 | P0 |
| D | `pipeline_v10.py` inference | P1 |

**Не параллелить до P0:** иначе три разных API batch/model.

## Команды

```bash
# smoke — one song overfit (mel tower)
python workspace/train/v10/train_smoke.py

# MERT: warm cache for one song, then smoke with mert tower
python workspace/warm_mert_cache.py --song-id <id>
python workspace/train/v10/train_smoke.py --audio-tower mert --song-id <id>

# warm all M3 songs (slow; needs GPU + transformers)
python workspace/warm_mert_cache.py --all-m3

# slice unit test (no MERT install)
python workspace/train/v10/test_mert_cache.py

# full train (after P1)
python workspace/train/v10/train.py --audio-tower mel --n-cross-layers 1 --classes v01
```

## Reuse

- `ChartChunkDataset` / `chunk_cache` — mel features
- `train_m5.py` — song splits, golden eval, AMP
- `weights.compute_note_class_weights`
- `grid.stitch_overlap_predictions`
