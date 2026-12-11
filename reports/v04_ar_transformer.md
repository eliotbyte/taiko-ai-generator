# v0.4 — AR transformer (audio cross-attn + event tokens)

**Date:** 2026-06-19  
**Status:** v0.4b — full Normal notation + full-song decode

## Token format (v0.4b)

| Token | id | Grid meaning |
|-------|-----|--------------|
| DON / KA / DON_BIG / KA_BIG | 3–6 | hits |
| ROLL_START / ROLL_BIG / ROLL_END | 7–9 | drumroll spans |
| BALLOON | 10 | balloon head |
| GAP_k | 11+k | k REST slots since last event |

Vocab=43. Seq cap **2048** (fits Atarashii ~900 tok, CRUXNAUT ~1200).

Rolls/balloons are **events**, not silent gaps — matches ESE TJA.

## Inference (fixed)

- **One AR pass** over full song slot memory (≤2048 slots)
- No per-chunk decode, no overlap stitch
- Global `beat_idx = slot_i / n_slots`

## Training

```powershell
python -u workspace/train/train_v04.py --device auto --storage mmap --batch-size 8
```

batch=8 (long seq 2048 × audio 2048).

## Files

```
train/v04_labels.py      # 9-class grid labels
train/v04_tokens.py      # gap + type codec
train/v04_grammar.py
train/v04_model.py
train/v04_dataset.py
train/train_v04.py
inference/pipeline_v04.py
```

## Still later (v0.4c)

- Prefix ref tokens (Easy → Normal)
- GOGO / SCROLL tokens
- Section-chunked AR for Oni 2000+ events
