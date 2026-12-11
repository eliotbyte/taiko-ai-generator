# v0.1 Grid Experiment

**Hypothesis:** 13-class slot CE + cascade fails; **REST/DON/KA on Normal only** is learnable from audio.

## Setup

| | |
|---|---|
| Classes | REST, DON, KA (BIG/2P→don/ka, rolls→REST) |
| Stage | Normal only, no cascade |
| Loss | note CE only (no gogo/scroll) |
| Init | M3 mel trunk, **fresh 3-class head** |
| Metric | **golden inference F1** (primary), composition_bad |
| Target | golden F1 ≥ 0.35 |

## Run

```powershell
cd C:\eliotbyte\taiko
python -u workspace/train/train_v01.py --device auto --storage mmap --batch-size 512
```

## Decision matrix (after ~10–15 epochs)

| golden F1 | Action |
|-----------|--------|
| < 0.25 | Audio/grid mismatch; fix features or BPM before AR |
| 0.25–0.35 | Grid viable; add BIG, gogo, rolls as postprocess |
| > 0.35 | Continue v0.2 on same stack |

## Artifacts

- `workspace/train/outputs/v01/v01_grid.pt`
- `workspace/train/outputs/v01/v01_report.json`
