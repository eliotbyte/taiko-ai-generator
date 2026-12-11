# Offset Evaluation (M0)

**Script:** `workspace/offset_eval.py`
**Data:** `reports/offset_eval_data.json`

GT: `OFFSET` from `.tja` / unified.jsonl. Audio: first 30s mono @ 22050 Hz.

## CNN training (abandoned)

Mel CNN trained on GT offsets did **not** beat simple heuristics
(median AE 0.27s vs first_onset 0.24s). Artifacts removed.
Inference uses **heuristics + Beat This!** only.

## Results (validation set)

| Method | MAE (s) | Median AE | P90 AE | <=100ms | <=250ms |
|--------|--------:|----------:|-------:|--------:|--------:|
| heuristic | 1.1213 | 0.2439 | 3.6899 | 43.78% | 50.2% |
| first_onset | 1.1213 | 0.2439 | 3.6899 | 43.78% | 50.2% |
| median | 0.8543 | 0.381 | 2.033 | 16.06% | 38.15% |
| beat_this_downbeat | 1.2283 | 0.657 | 3.562 | 44.98% | 45.38% |
| beat_this_phase | 2.3443 | 1.657 | 5.697 | 12.05% | 20.08% |
| phase_search | 2.9672 | 2.0937 | 7.1158 | 18.07% | 22.89% |

## Inference

- Default: `predict_offset(path, method="heuristic")` (= first_onset)
- Beat This!: `method="beat_this_downbeat"`
- Target: median AE **< 0.25 s** on val.

## Worst 5 (heuristic)

| Song | GT | Pred | Error |
|------|---:|-----:|------:|
| 01 Pop/San Ren | -12.17 | -0.2322 | 11.9378 |
| 05 Variety/I Was Born to Love You | -12.231 | -2.6935 | 9.5375 |
| 01 Pop/Playback Part 2 | -8.235 | -0.0697 | 8.1653 |
| 01 Pop/Qiang Jun Ling | -7.131 | -0.209 | 6.922 |
| 02 Anime/Mahou Sentai Magiranger | -6.526 | -0.3483 | 6.1777 |
