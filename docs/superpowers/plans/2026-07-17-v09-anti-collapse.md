# v0.9 Anti-Collapse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prevent a trained v0.9 event decoder from selecting DON for every hit without changing v0.8 or running a long train.

**Architecture:** Keep GAP timing greedy. Apply class balancing only to DON/KA targets in the existing loss. At inference, sample only the type conditional on an already-selected hit and prevent runs longer than two identical types. Golden charts containing at least 20 hits and zero KA are non-deployable.

**Tech Stack:** Python, PyTorch, pytest.

## Global Constraints

- Change only v0.9 files.
- No full or long training.
- Add tests before production code.

---

### Task 1: Define anti-collapse contracts

**Files:**
- Modify: `workspace/train/test_v09_production.py`

- [ ] Add failing tests proving KA loss weighting raises only KA-target hit CE, seed-stable type selection can select non-argmax KA, the third identical hit is blocked, and zero-KA long charts receive deploy score zero.
- [ ] Run: `python -m pytest workspace/train/test_v09_production.py -q`
- [ ] Confirm failure because the new API/behaviour is absent.

### Task 2: Implement minimum v0.9 controls

**Files:**
- Modify: `workspace/train/v09_model.py`
- Modify: `workspace/train/train_v09.py`

- [ ] Add weighted DON/KA CE (`ka_weight=1.84`) and configurable hit-loss weight.
- [ ] Add a seeded DON/KA-only sampler and a max-two-identical-hit guard to `generate()`, retaining greedy GAP/EOS timing decisions.
- [ ] Hard-reject long zero-KA golden results in `deploy_score`, and do not promote rejected checkpoints.
- [ ] Run: `python -m pytest workspace/train/test_v09_production.py workspace/train/test_v09_tokens.py workspace/train/test_v09_eval.py workspace/train/test_v09_golden.py -q`
- [ ] Run: `python -m py_compile workspace/train/v09_model.py workspace/train/train_v09.py`

### Task 3: Document result

**Files:**
- Modify: `codex-output.txt`

- [ ] Record exact code changes, test command/output, limitations, and the Docker GPU training command.
