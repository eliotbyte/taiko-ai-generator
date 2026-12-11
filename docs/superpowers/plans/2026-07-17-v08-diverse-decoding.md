# v0.8 diverse decoding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make v0.8 inference avoid greedy single-type chart spam without retraining.

**Architecture:** Keep onset threshold decoding unchanged. Add a small pure helper which samples the DON/KA type from temperature-scaled logits with an optional seeded `torch.Generator`, then applies a per-song maximum same-hit run guard. `V08SlotARModel.generate()` feeds the guarded sampled token back autoregressively and exposes settings to the inference pipeline.

**Tech Stack:** Python 3, PyTorch, pytest.

## Global Constraints

- Do not run full training; execute only unit tests and a short model smoke test.
- Default onset threshold remains `0.45`.
- Default `type_temperature=0.85`, `type_top_p=1.0`, `max_same_hit_run=2`.
- Sampling must be repeatable when `seed` is supplied.

---

### Task 1: Test the decoding contract

**Files:**
- Modify: `workspace/train/test_v08_model.py`

**Interfaces:**
- Consumes: `train.v08_model.decode_v08_logits`.
- Produces: tests requiring temperature sampling, a seed and run-length enforcement.

- [ ] **Step 1: Write failing tests**

```python
def test_decode_seed_is_repeatable_and_can_sample_both_types():
    onset = torch.full((1, 8, 1), 5.0)
    logits = torch.tensor([[[0.0, 0.0]]]).expand(1, 8, 2).clone()
    first = decode_v08_logits(onset, logits, type_temperature=0.85, seed=7)
    second = decode_v08_logits(onset, logits, type_temperature=0.85, seed=7)
    assert torch.equal(first, second)
    assert set(first[0].tolist()) == {V08_TOK_DON, V08_TOK_KA}


def test_decode_limits_consecutive_equal_hit_types():
    onset = torch.full((1, 6, 1), 5.0)
    logits = torch.tensor([[[8.0, 0.0]]]).expand(1, 6, 2).clone()
    out = decode_v08_logits(onset, logits, max_same_hit_run=2, seed=1)[0].tolist()
    assert all(out[i] != out[i - 1] or out[i] != out[i - 2] for i in range(2, len(out)))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest workspace/train/test_v08_model.py -q`

Expected: FAIL because `decode_v08_logits` does not accept `type_temperature`, `seed`, or `max_same_hit_run`.

### Task 2: Implement bounded type sampling

**Files:**
- Modify: `workspace/train/v08_model.py`
- Test: `workspace/train/test_v08_model.py`

**Interfaces:**
- Consumes: onset logits `(B,T,1)`, type logits `(B,T,2)`, and decoding settings.
- Produces: `decode_v08_logits(..., type_temperature: float = 0.85, type_top_p: float = 1.0, max_same_hit_run: int = 2, seed: int | None = None) -> Tensor`.

- [ ] **Step 1: Write minimal implementation**

```python
generator = torch.Generator(device=type_logits.device)
if seed is not None:
    generator.manual_seed(seed)
for batch_idx in range(type_logits.shape[0]):
    run_type, run_length = V08_TOK_REST, 0
    for slot_idx in range(type_logits.shape[1]):
        if not is_hit[batch_idx, slot_idx]:
            run_type, run_length = V08_TOK_REST, 0
            continue
        probs = torch.softmax(type_logits[batch_idx, slot_idx] / type_temperature, dim=-1)
        # For a saturated same-type run, prohibit that type before multinomial.
        if run_length >= max_same_hit_run:
            probs[run_type - 1] = 0
            probs = probs / probs.sum()
        token = torch.multinomial(probs, 1, generator=generator).item() + 1
```

- [ ] **Step 2: Run focused test suite**

Run: `python -m pytest workspace/train/test_v08_model.py -q`

Expected: PASS.

### Task 3: Expose the safe defaults at generation and pipeline boundaries

**Files:**
- Modify: `workspace/train/v08_model.py`
- Modify: `workspace/inference/pipeline_v08.py`
- Test: `workspace/train/test_v08_model.py`

**Interfaces:**
- Consumes: `V08SlotARModel.generate(..., type_temperature=0.85, type_top_p=1.0, max_same_hit_run=2, seed=None)`.
- Produces: `V08SlotARChartInference.run(..., type_temperature=0.85, type_top_p=1.0, max_same_hit_run=2, seed=None)` forwarding settings to `generate`.

- [ ] **Step 1: Add parameters and forward them**

```python
labels = ar_model.generate(
    ...,
    hit_threshold=hit_threshold,
    type_temperature=float(run_kw.get("type_temperature", 0.85)),
    type_top_p=float(run_kw.get("type_top_p", 1.0)),
    max_same_hit_run=int(run_kw.get("max_same_hit_run", 2)),
    seed=run_kw.get("seed"),
)
```

- [ ] **Step 2: Run focused regression suite**

Run: `python -m pytest workspace/train/test_v08_model.py -q`

Expected: PASS.

### Task 4: Smoke-test and record status

**Files:**
- Modify: `codex-output.txt`

**Interfaces:**
- Consumes: modified decoder and its tests.
- Produces: a Russian status with changed files, test result and next one-command action.

- [ ] **Step 1: Run a no-training smoke test**

Run: `python -m pytest workspace/train/test_v08_model.py -q`

Expected: all tests pass; no dataset or GPU required.

- [ ] **Step 2: Append the result to `codex-output.txt`**

Include defaults and the command for a real checkpoint inference, without running full training.

## Self-review

- Coverage: Tasks 1–2 implement and verify sampling plus anti-repeat; Task 3 connects them to production inference; Task 4 records verification and next action.
- No placeholders: every changed file, interface and test command is explicit.
- Type consistency: all runtime settings use the same names at decoder, model and pipeline layers.
