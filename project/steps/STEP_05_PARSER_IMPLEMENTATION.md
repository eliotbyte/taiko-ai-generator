# STEP_05 — Parser Implementation

## Objective

Build a reliable parser for all chart files in the dataset.

## Prerequisites

- STEP_03 completed (format spec)
- STEP_04 completed (know scale and edge cases)

## Tasks

- Implement parser in `workspace/chart_parser.py`
- Load all chart files; log failures without crashing
- Validate parsed output against STEP_03 spec
- Unit tests or spot-check script on known samples
- Document API: what objects the parser returns

Handle invalid files gracefully (skip + report, do not modify `dataset/`).

## Output

- `workspace/chart_parser.py`
- `reports/parser_report.md` (coverage, error rate, example outputs)

## Success Criteria

- ≥95% of chart files parse successfully, or failures are categorized and explained.
- Parsed structure matches `format_analysis.md`.
- Parser is importable and documented.

## Scope

Do **only** this step. Do not build unified dataset or train models.
