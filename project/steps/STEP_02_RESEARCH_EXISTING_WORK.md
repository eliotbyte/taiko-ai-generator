# STEP_02 — Research Existing Work

## Objective

Survey prior art **before** investing in parsers and models — avoid reinventing the wheel.

## Prerequisites

- STEP_01 completed (know what data you actually have)

## Tasks

Search and summarize:

- Taiko / Taiko no Tatsujin chart generation (tools, papers, repos)
- `.tja` format documentation and existing parsers
- osu! / rhythm-game chart generation (audio → notes)
- audio-to-chart / automatic charting ML approaches
- beat tracking + heuristic charting baselines

For each relevant source, capture:

- input (audio / MIDI / symbols)
- output (chart format)
- approach (rules / ML / hybrid)
- data requirements
- license / reproducibility
- link or citation

Compare approaches against **our dataset** (from STEP_01): what is directly applicable?

## Output

- `reports/research_review.md`

## Success Criteria

- At least 5 relevant sources reviewed (mix of Taiko-specific and general rhythm-game).
- Clear recommendation: which approaches fit our data and goal.
- Open questions listed for STEP_03 (format) and STEP_08 (baseline).

## Scope

Do **only** this step. Do not implement parsers or train models.
