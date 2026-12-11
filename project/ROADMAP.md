# ROADMAP.md

Research phase — complete. Training experiments ongoing (see `project/PROJECT_STATE.md`).

**Current goal:** human-like Normal charting with melody-aware rhythm + controllable difficulty — see `PROJECT_STATE.md` § «Current training goal».

* [x] STEP_01–09 — dataset, parser, plan (`reports/`)
* [x] M1–M4 — grid cascade baseline
* [x] v0.1 — Normal 3-class grid (`golden_f1=0.210`)
* [x] v0.3 — song context GRU (failed vs v0.1)
* [ ] **v0.4b** — AR transformer + full notation ← **next train**
* [ ] v0.4c — prefix ref (Easy→Normal) in token space
* [ ] v0.2 — cross-diff grid transform (optional if v0.4 works)

Step files: `project/steps/STEP_XX_*.md`  
**Status & commands:** `project/PROJECT_STATE.md`
