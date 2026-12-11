# AGENT_RULES.md

## Project Goal

Build a complete machine learning pipeline capable of generating Taiko charts from audio files.

**Current phase:** RESEARCH AND DATASET ANALYSIS.

Model training is **NOT** allowed until STEP_09 is completed and approved by a human.

---

## Directory Rules

| Path | Rule |
|------|------|
| `dataset/` | **Read-only.** Never modify. |
| `workspace/` | Scripts, parsers, experiments. |
| `reports/` | Human-readable reports and findings. |
| `project/` | Roadmap, step specs, project state. |

---

## Agent Workflow

**Before any task:**

1. Read `project/PROJECT_STATE.md`
2. Read `project/ROADMAP.md`
3. Read the **current** step file in `project/steps/`

**After completing a task:**

1. Write report(s) to `reports/` (and code to `workspace/` if required)
2. Update `project/PROJECT_STATE.md` (status, findings, next action)
3. Check off the step in `project/ROADMAP.md`
4. **Stop.** Do not start the next step unless explicitly instructed.

**Per conversation:** execute **one** step only.

---

## OpenHands tool calls

When using `execute_bash`, `str_replace_editor`, or similar tools, **always** include `security_risk`:

- `LOW` — read-only (ls, cat, grep, python script that only writes to `reports/` or `workspace/`)
- `MEDIUM` — edits in `workspace/`, `reports/`, `project/`
- `HIGH` — never unless user explicitly asks

Prefer `str_replace_editor` for editing markdown in `project/`. Do not use bash `sed` for simple file updates.

---

## Mandatory Requirements

- Reproducible scripts for anything non-trivial.
- Never store important findings only in chat.
- Every report must include: objective, methodology, findings, issues, next steps.

---

## Research Priority (step order)

1. Dataset inventory
2. **Existing work** (papers, parsers, tools — before deep implementation)
3. Chart format understanding
4. Dataset statistics
5. Parser implementation
6. Unified dataset representation
7. Audio analysis (after unified schema; confirms audio → chart feasibility)
8. Baseline design (non-neural floor)
9. Training plan (design only — no training runs)

Steps 1–8 must be done before training is planned. Step 9 requires human sign-off before any training code runs.
