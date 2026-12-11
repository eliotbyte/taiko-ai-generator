# Mapper style clustering — STEP_10

**Backend:** `chart_fingerprint_v2`  
**Songs clustered:** 2602 (on `Normal`)  
**K:** 12, **PCA:** 20

## Config

- chunk mean+std: `False`
- BPM z-score: `False`
- demean group: `pack`

## Chunk features

`nps_beats`, `don_ratio`, `ka_ratio`, `big_ratio`, `roll_ratio`, `balloon_ratio`, `gogo_ratio`, `scroll_std`, `scroll_mean`, `mean_ioi_beats`, `ioi_std_beats`, `stream_rate`, `jack_rate`, `alt_rate`, `burst_rate`, `sparse_rate`, `hidden_ratio`, `roll_start_ratio`, `hand_ratio`, `streak_max_norm`

## Song-level features

`cascade_overlap`, `density_vs_lower`, `level_norm`

## Cluster sizes

| cluster | n |
|---------|---:|
| 0 | 237 |
| 1 | 34 |
| 2 | 406 |
| 3 | 440 |
| 4 | 17 |
| 5 | 94 |
| 6 | 332 |
| 7 | 172 |
| 8 | 296 |
| 9 | 32 |
| 10 | 245 |
| 11 | 297 |

## NOTESDESIGNER validation

Labeled: **41** | macro purity (n≥3): **0.545** | Kuboken: **0.538**

| designer | n | top_cluster | purity |
|----------|---:|-------------|-------:|
| Kuboken | 26 | 2 | 0.538 |
| Kijikiji | 4 | 8 | 0.5 |
| Sasaoka | 3 | 10 | 0.667 |
| Matsumoto | 2 | 2 | 1.0 |
| Kawagen Collagen | 2 | 10 | 0.5 |
| Nocchi | 1 | 2 | 1.0 |
| Takahashi | 1 | 10 | 1.0 |
| Ojima | 1 | 0 | 1.0 |
| Etou & Fumen Reader & Takahashi | 1 | 2 | 1.0 |

## Ablation top 10

| score | kuboken | macro | k | diff | std | bpm_z | group |
|------:|--------:|------:|--:|------|----:|------:|-------|
| 1.621 | 0.538 | 0.545 | 12 | Normal | False | False | pack |
| 1.469 | 0.462 | 0.545 | 12 | Hard | False | False | pack |
| 1.379 | 0.462 | 0.455 | 12 | Normal | True | False | genre |
| 1.348 | 0.462 | 0.424 | 12 | Normal | False | False | genre |
| 1.301 | 0.423 | 0.455 | 12 | Normal | True | False | none |
| 1.301 | 0.423 | 0.455 | 12 | Normal | False | True | none |
| 1.270 | 0.423 | 0.424 | 12 | Hard | False | False | genre |
| 1.270 | 0.423 | 0.424 | 20 | Normal | False | False | genre |
| 1.255 | 0.385 | 0.485 | 16 | Hard | False | False | pack |
| 1.240 | 0.423 | 0.394 | 16 | Normal | False | False | genre |

Output: `workspace/data/chart_style.jsonl`
