# v0.3 — Song context (past chunk + GRU)

**Status:** implemented

## Problem

v0.1 chunks are i.i.d. — no memory of prior chart decisions. Boundaries break; motifs don't repeat.

## Solution

Two mechanisms, one model (`SongContextGridModel`):

1. **Past-chunk conditioning** — full previous 8-beat window (32 slots) as `past_mask` / `past_types`
2. **GRU song state** — `recurrent_in` → `recurrent_out` carried across all chunks at inference

Training: TBPTT sequences of `CONTEXT_SEQ_LEN=8` consecutive chunks; scheduled sampling on past labels from ep 6.

Inference: strided chunks (4-beat stride, 4-beat overlap) + `stitch_overlap_predictions`.

## Files

```
train/constants.py          OVERLAP_*, RECURRENT_HIDDEN, CONTEXT_SEQ_LEN
train/model.py              SongContextGridModel
train/context_dataset.py    SongContextSequenceDataset
train/train_v03.py
train/grid.py               iter_chunks(stride), stitch_overlap_predictions
inference/pipeline_context.py  ContextChartInference
```

## Run

```powershell
python -u workspace/train/train_v03.py --device auto --storage mmap --batch-size 64
```

Init from `v01_grid.pt` (trunk); past/GRU layers fresh.

Golden eval uses `ContextChartInference` (full song context).

## vs v0.2

| | v0.2 | v0.3 |
|---|------|------|
| Ref source | other difficulty R | **previous time chunk** |
| Memory | none | **GRU + 32-slot past** |
| Inference | chain Oni→Normal | sequential + overlap stitch |

Can combine later: past chunk + cross-diff ref in one forward.
