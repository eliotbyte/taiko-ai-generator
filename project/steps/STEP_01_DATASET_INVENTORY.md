# STEP_01 — Dataset Inventory

## Objective

Create a complete inventory of the dataset before any parsing or modeling.

## Prerequisites

None. This is the first step.

## Tasks

Determine:

- number of songs
- number of chart files
- directory structure (top-level and per-pack)
- file formats present (extensions, sidecar files: audio, images, etc.)
- pairing between charts and audio (if any)
- missing or orphaned files
- corrupted or unreadable files (sample check)

## Output

- `reports/dataset_inventory.md`
- optional: `workspace/inventory_dataset.py` (reproducible script)

## Success Criteria

- Report lists counts and structure with concrete paths/examples.
- Unknowns are explicitly listed, not guessed.
- Script can be re-run to reproduce the inventory.

## Scope

Do **only** this step. Do not parse chart internals or research papers yet.
