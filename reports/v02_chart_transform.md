# v0.2 — Chart transform model (dual-mode)

**Date:** 2026-06-18  
**Status:** design + code stub (v0.1 gate: golden F1 ≥ 0.25)

## Point

We do **not** do deterministic cascade (subsampling onsets, NPS caps, rules).

We train a **single neural model** with two capabilities:

1. **Generate from scratch** — audio → chart at difficulty *D* (no reference chart).
2. **Retarget from reference** — audio + reference chart at difficulty *R* → chart at difficulty *D*.

Reverse cascade (Oni → Normal) is one **instance** of (2), not the whole story.

```
                    ┌─────────────────────────────────┐
  audio ───────────►│                                 │
                    │  shared mel trunk + slot head   ├──► chart @ D
  ref chart @ R ───►│  (reference conditioning)         │
                    └─────────────────────────────────┘
```

Same weights; reference is optional (mask off = mode 1).

---

## Why this matches Taiko data

GT charts are related across difficulties on the **same grid**:

- ~87–95% Easy note times appear in Normal (same song, same BPM).
- Higher diffs **add and rewrite**, not independent random charts.

A mapper workflow is closer to:

> «I have a phrase layout (dense ref) → simplify / repattern for Normal → simplify for Easy»

than to:

> «I roll dice on Easy, then blindly add notes for Normal».

Mode (2) learns **chart-to-chart transformation** conditioned on audio (what still fits the music).

Mode (1) is required for inference when no good reference exists, cold start, or reference pass failed.

---

## Modes (formal)

| Mode | Inputs | Output | Train fraction (suggested) |
|------|--------|--------|----------------------------|
| **A — unconditional** | mel, slot feats, stage=D | labels @ D | 40% |
| **B — reference** | + ref_mask, ref_types @ R | labels @ D | 60% |

*R* and *D* are stage embeddings; *R* ≠ *D* during training for mode B.

Example pairs for mode B:

| R (reference) | D (target) | Interpretation |
|---------------|------------|----------------|
| Oni | Normal | simplify dense chart |
| Oni | Easy | strong simplification |
| Normal | Easy | classic forward step |
| Hard | Normal | rare “densify down” (still in data) |
| Normal | Hard | upward retarget (add difficulty) |

Sample pairs from dataset; don’t hardcode only Oni→Normal.

**Dropout:** with prob *p*\_uncond (e.g. 0.3) zero ref even in mode B → model can’t rely only on reference.

---

## Data multiplier (16× per chunk)

One 8-beat grid chunk already has **4 difficulty labels** on the same mel (Easy / Normal / Hard / Oni). v0.2 **multiplexes** each chunk into **16 training rows** without extra audio I/O:

| Variants | Count | Mode | What the model sees |
|----------|-------|------|---------------------|
| 0–3 | 4 | **A** | mel → chart @ D, D ∈ {Easy, Normal, Hard, Oni}, ref off |
| 4–15 | 12 | **B** | mel + GT chart @ R → chart @ D, all ordered pairs R ≠ D |

**Effective dataset size** (same songs, same cache build as M3 4-stage):

```
N_train_v02 ≈ N_chunks_4stage × 16
            ≈ 92841 × 16 ≈ 1.49M rows   (if all 4 stages present per chunk)
```

Val scales the same way (~9180 × 16 ≈ 147k).

**Why 12 pairs, not 6:** Easy↔Normal and Oni→Normal are **different tasks** (direction + density). Bidirectional pairs double supervision on the same mel — cheap regularizer.

**Training schedule (suggested):**

1. **Epochs 1–5:** mode B ref = **GT @ R** only; mode A mixed (~25% of batch via index balance).
2. **Epochs 6+:** scheduled sampling — with prob 0.3 replace ref with **model(audio, R)** (detached).
3. **Always:** ref dropout 0.3 on mode B so single-shot mode A stays usable.

**Inference chains** (not multiplied at train time — pick at eval):

- Reverse: Oni → Normal → Easy (3 forward passes / chunk)
- Forward: Easy → Normal → Hard → Oni
- Single-shot: Normal only (mode A)

Rotating pairs at train time means the model sees every (R, D) over many epochs even with one epoch ≈ one pass over physical chunks.

---

## Label space (inherits v0.1)

**Phase v0.2a:** REST | DON | KA (Normal / Easy / Hard / Oni), rolls → REST in labels.

**Phase v0.2b:** + BIG, then rolls as spans (later).

Reference conditioning uses **same 3-class** (or full) vocabulary for `ref_types`.

---

## Model (delta from current `CascadeGridModel`)

Already have per-slot:

```python
condition_mask   # float, 1 = ref has note at slot
condition_types  # int, ref note class at slot
stage            # target difficulty D
```

**Rename conceptually:** `condition_*` = **reference chart**, not “prior cascade stage”.

Changes:

| Piece | v0.1 / M3 | v0.2 |
|-------|-----------|------|
| `PRIOR_STAGE` | fixed Easy→Normal→… | **sampled (R, D)** per batch |
| `use_cascade` | optional off | **on** for mode B |
| Reference source | always lower diff | **any R ≠ D** from same song |
| Inference order | Easy→Oni | **configurable**; default Oni→Normal→Easy for deploy |

Optional extensions (v0.3):

- `ref_stage_embed` — explicit “reference was Oni” vs “reference was Normal”
- `delta_head` — predict only slots where ref ≠ target (plan §1.4); optional aux loss

---

## Training recipe

### Stage 0 — v0.1 (running)

Normal only, no reference, 3-class. **Gate:** golden F1 ≥ 0.25 (audio works).

### Stage 1 — dual-mode v0.2

**Data:** same `ChartChunkDataset` grid; for each chunk sample target stage *D*, sample reference stage *R* uniformly from {Easy, Normal, Hard, Oni} \\ {D} (or weighted toward higher R when D is lower).

**Reference labels:**

```python
ref_mask[i]  = 1.0 if ref_label[i] != REST else 0.0
ref_types[i] = ref_label[i]
```

**Loss:** note CE only (v0.1); optional weight slots where ref ≠ target higher.

**Scheduled sampling (mode B only):**

- Epochs 1–5: ref = **GT** chart @ R
- Epochs 6+: with prob `ss`, ref = **model(audio, R)** from mode A (stopgrad or detached)

Mode A batches mixed in so mode B doesn’t assume perfect ref.

### Stage 2 — full-song inference

For deploy (example reverse chain):

```
Oni_pred  = model(audio, ref=None,  D=Oni)
Normal_pred = model(audio, ref=Oni_pred, D=Normal)
Easy_pred   = model(audio, ref=Normal_pred, D=Easy)
```

Also support **single-shot:** `Normal_pred = model(audio, ref=None, D=Normal)` — must work from mode A training.

---

## Evaluation

| Metric | When |
|--------|------|
| **golden F1** @ D | primary, full inference |
| **composition_ok** | sustained spam check |
| Mode A only F1 | ablation: scratch vs ref-assisted |
| Mode B oracle F1 | ref = GT @ R (ceiling) |
| Mode B pred F1 | ref = pred @ R (deploy) |
| Cascade inclusion | % GT Easy times hit in pred Normal (±25 ms) |

**Compare:**

- Forward chain: Easy→Normal→… (old)
- Reverse chain: Oni→Normal→Easy
- Single-shot Normal (no ref)

Pick chain by best golden F1 on val, not by folklore.

---

## Implementation sketch (files)

```
train/v02_pairs.py         # sample (R, D), ref_mask/types, SS helper  ✓
train/v02_dataset.py       # 16× multiplex per chunk                  ✓
train/train_v02.py           # dual-mode train + golden eval            ✓
inference/pipeline_v02.py    # chain inference (Oni→Normal→Easy…)      ✓
reports/v02_chart_transform.md
```

Reuse: mel trunk init from M3/v0.1, mmap cache, `eval_golden.py`.

`PRIOR_STAGE` in constants → deprecate; replace with `REF_TARGET_PAIRS` or dynamic sampling.

---

## What we explicitly reject

- Subsampling onsets by NPS for higher/lower diffs
- `Easy ⊂ Normal` enforced by rules post-hoc
- Training only forward cascade because “maps are authored that way”
- 13-class slot CE before 3-class works

---

## Open questions

1. **Reference vocabulary:** 3-class ref for 3-class target, or full 13-class ref embedding?
2. **Upward pairs** (Normal→Hard): include from start or only downward simplification?
3. **One model vs two heads:** single head + stage embed likely enough for v0.2a.
4. **SS on reference:** detach ref forward pass always, or joint finetune end-to-end?

---

## Success criteria (v0.2)

| | Target |
|---|--------|
| Mode A Normal golden F1 | ≥ v0.1 best |
| Mode B Normal, oracle Oni ref | **> Mode A** by +0.05 F1 |
| Mode B Normal, pred Oni ref | ≥ Mode A (ref helps, not hurts) |
| Reverse chain vs forward chain | winner by golden F1 on 10 holdout |

If oracle helps but pred ref doesn’t → improve Oni mode A first.

---

## Relation to AR / LLM tokens

This design is **grid + reference conditioning**, not autoregressive tokens. If v0.2 plateaus, AR event sequence with “prefix = reference chart tokens” is the same dual-mode idea in token space — revisit after grid v0.2 numbers.
