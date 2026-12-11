# STEP_04 — Dataset Statistics

## Objective

Quantitatively describe the dataset using shallow reads (metadata + line counts where possible).

## Prerequisites

- STEP_01 completed
- STEP_03 completed (know which fields to extract)

## Tasks

Calculate (dataset-wide and per-pack where useful):

- difficulty distribution
- BPM distribution
- song / chart length distribution
- note count distribution
- notes-per-second distribution
- note type ratios (DON / KA / special)
- charts without matching audio (if applicable)

Use scripts; do not hand-count.

Flag outliers (extremely dense/sparse charts, broken BPM, etc.).

## Output

- `reports/dataset_statistics.md`
- `workspace/dataset_statistics.py` (reproducible)

## Success Criteria

- Statistics backed by script output (tables or summary numbers in report).
- Distributions described with min / max / median / percentiles where relevant.
- Implications for modeling noted (class imbalance, length limits, etc.).

## Scope

Do **only** this step. Full parsing pipeline is STEP_05.
