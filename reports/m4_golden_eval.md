# M4 Golden Eval Baseline (M3 checkpoint)

Honest deploy metric: **full-song cascade inference** on 10 holdout golden charts (`test_holdout.json` → `golden_ids`), Normal difficulty, GT BPM timeline.

Checkpoint: `workspace/train/outputs/m3/m3_cascade.pt`

## Summary

| Metric | Value | Notes |
|--------|-------|-------|
| Val chunk onset F1 (Normal) | **0.610** | Teacher forcing + GT cascade conditioning — **not deployable** |
| Holdout chunk F1 (Normal) | **0.645** | Same eval path, 50 untouched songs |
| **Golden export F1** (collapsed don/ka, ±25ms) | **0.197** | From cached `*_pred.tja` vs `*_gt.tja` |
| **Golden inference F1** (type-aware, collapsed) | **0.229** | Live inference + `collapse_slots_for_export` |
| Golden precision / recall | 0.14 / 0.64 | High recall, massive FP (density spam) |
| Composition `generation_ok` | **0 / 10** | All songs fail sustained-spam checks |
| Pred raw sustained share | **~100%** | GT ~5–15% |

**Takeaway:** M3 val F1 ~0.61 is misleading. Real playable quality on golden is **F1 ~0.20**, driven by ~5× note over-density and roll/balloon collapse spam.

## Per-song (export F1, collapsed timing)

| Song | F1 | P | R | pred | gt |
|------|-----|-----|-----|------|-----|
| Atarashii Hikari | 0.21 | 0.13 | 0.63 | 1535 | 311 |
| Cotton Candy | 0.24 | 0.14 | 0.75 | 1330 | 250 |
| Geragera | 0.17 | 0.10 | 0.50 | 1956 | 409 |
| Fun! Fun! Fun! | 0.21 | 0.12 | 0.91 | 911 | 122 |
| Cirno's Math | 0.24 | 0.14 | 0.72 | 1931 | 382 |
| Charlie Dash! | **0.01** | 0.01 | 0.03 | 1346 | 298 |
| CHAOTiC BATTLE | 0.18 | 0.12 | 0.39 | 1479 | 444 |
| CRUXNAUT | 0.28 | 0.16 | 0.88 | 2761 | 517 |
| Dark Ex Machina | 0.19 | 0.12 | 0.46 | 2782 | 717 |
| Sakura -Haru- | 0.12 | 0.07 | 0.27 | 574 | 158 |

Worst: **Charlie Dash!** (sparse classical, model dumps sustained everywhere).

## Slot-level confusion (Normal, aligned grid)

Source: `workspace/eval_golden_confusion.py` → `golden/confusion_normal.json`

| Class | GT slots | Pred slots | Pred share | Recall |
|-------|----------|------------|------------|--------|
| REST | 12 355 | 1 123 | 6% | 0.08 |
| DON | 2 115 | 0 | 0% | 0.00 |
| KA | 1 097 | 0 | 0% | 0.00 |
| ROLL_BIG_START | 214 | 9 781 | **55%** | 0.43 |
| BALLOON_BIG_START | 32 | 6 651 | **38%** | 0.00 |

Per-song pred sustain on aligned slots: **86–96%** (GT REST ~65–76%).

**Root cause:** inverse-frequency CE weights made REST errors cheap (~90% of slots). Model learns “always predict sustained” — locally high recall on roll-ish classes, zero don/ka at slot level, export collapse turns spam into don/ka FP.

## Composition (Normal)

All 10 songs: `sustained_spam>=50%`, roll/balloon ratios 3×–147× GT.

Example (Atarashii Hikari): pred raw 1535 notes vs GT 339; sustained 100% vs 8%; roll ratio 11×.

## M5 mitigations (implemented)

1. **`train/weights.py`** — `compute_note_class_weights`: REST loss floor (`2×` max rare note weight), sustain classes `0.25×`.
2. **`train/eval_golden.py`** — golden inference F1 + composition during training (no disk export).
3. **`train/train_m5.py`** — init from M3, early stop on `golden_f1_normal`, lower SS cap (0.35), SS warmup 8.
4. **`eval_golden_confusion.py`** — per-class slot confusion for debugging.

### Run M5

```powershell
cd C:\eliotbyte\taiko
python workspace/train/train_m5.py --device auto --golden-every 5
```

Target: golden F1 ≥ 0.35, composition_bad < 10/10.

## Artifacts

- `workspace/train/outputs/m4/golden/f1_report_normal.json`
- `workspace/train/outputs/m4/golden/composition_report_normal.json`
- `workspace/train/outputs/m4/golden/confusion_normal.json`
- `workspace/train/outputs/m3/m3_report.json`
