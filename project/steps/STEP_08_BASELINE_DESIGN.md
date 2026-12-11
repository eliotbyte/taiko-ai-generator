# STEP_08 — Baseline Design

## Objective

Design a **simple, non-neural baseline** to establish a floor before any deep learning.

## Prerequisites

- STEP_02, STEP_06, STEP_07 completed
- Human approval to proceed past research phase

## Tasks

Answer each item in the report:

### Problem framing

- [ ] Input: audio only, or audio + BPM metadata, or symbolic?
- [ ] Output: which note types, which difficulty level(s)?
- [ ] Evaluation: what metric (F1 per note type, offset error ms, player-facing proxy)?

### Baseline approach

- [ ] Beat / onset detection method (library or algorithm)
- [ ] Note type assignment rule (heuristic: alternating, energy-based, etc.)
- [ ] Density control (notes/sec cap, gap rules)
- [ ] How BPM and offset from chart metadata are used (if at all)

### Implementation plan

- [ ] Dependencies (librosa, madmom, etc.)
- [ ] Script outline (`workspace/baseline_chart.py`)
- [ ] Runtime estimate on one song / full dataset

### Risks

- [ ] Known failure modes (variable BPM, silence, drumless sections)
- [ ] What the baseline cannot do (rolls, complex patterns)

## Output

- `reports/baseline_design.md`

## Success Criteria

- Another developer could implement the baseline from this doc alone.
- Evaluation protocol is defined (not just architecture).
- Explicit go/no-go for neural approach with justification.

## Scope

Design only. Implementation can be a follow-up task after approval.
