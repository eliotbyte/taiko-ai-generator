# STEP_03 — Format Analysis

## Objective

Understand the chart format well enough to implement a parser.

## Prerequisites

- STEP_01 completed
- STEP_02 completed (use known `.tja` docs / parsers from research)

## Tasks

Identify and document:

- file extension(s) and encoding
- metadata structure (title, BPM, offset, difficulty, etc.)
- note/event representation (types: DON, KA, rolls, etc.)
- timing representation (ticks, ms, measures)
- difficulty / branch / player-count variants
- edge cases found in the wild (comments, malformed lines, multiple charts per file)

Parse and inspect **at least 20** diverse sample files (different packs, difficulties, lengths).

Cross-check findings with STEP_02 sources.

## Output

- `reports/format_analysis.md`
- optional: `workspace/format_samples/` (small anonymized snippets if useful)

## Success Criteria

- Chart format can be explained by a developer who has not seen the raw files.
- All note types and timing fields used in the dataset are documented.
- Known edge cases are listed with file examples.

## Scope

Do **only** this step. Do not build the full parser yet (that is STEP_05).
