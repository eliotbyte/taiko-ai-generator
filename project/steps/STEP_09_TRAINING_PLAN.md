# STEP_09 — Training Plan

## Objective

Produce an actionable ML training plan — **design document only**, no training runs.

## Prerequisites

- STEP_06, STEP_07, STEP_08 completed
- Explicit human approval to plan training (research phase done)

## Tasks

Answer each section:

### Data

- [ ] Training examples format (from unified schema)
- [ ] Input features (waveform, mel, chroma, beat-synced frames, etc.)
- [ ] Output representation (frame-wise classification, event sequence, transformer tokens)
- [ ] Train / val / test split (by song ID; leakage checks)
- [ ] Augmentation (pitch, tempo, noise — if any)

### Model

- [ ] Architecture candidates (1–3 options with tradeoffs)
- [ ] Why chosen over baseline from STEP_08
- [ ] Loss function(s) and class weights
- [ ] Sequence length / context window constraints

### Infrastructure

- [ ] Hardware requirements (VRAM, RAM, disk)
- [ ] Framework (PyTorch, etc.)
- [ ] Estimated training time per experiment
- [ ] Checkpointing and logging

### Evaluation

- [ ] Offline metrics
- [ ] Qualitative review protocol (how many songs to listen/play-test)
- [ ] Success threshold to beat baseline

### Execution

- [ ] Milestone 1: overfit single song
- [ ] Milestone 2: small subset
- [ ] Milestone 3: full dataset
- [ ] Risks and abort criteria

## Output

- `reports/training_plan.md`

## Success Criteria

- Plan is specific enough to start coding the training repo the next day.
- Hardware and timeline are realistic for available GPU.
- Open questions are listed, not hidden.

## Scope

Do **not** run training. Wait for human sign-off on the plan.
