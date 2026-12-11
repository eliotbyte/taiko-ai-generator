# STEP_06 — Unified Dataset

## Objective

Convert parsed charts into a single internal representation suitable for analysis and (later) training.

## Prerequisites

- STEP_05 completed (working parser)

## Tasks

- Define schema for unified examples (audio path, metadata, timed events)
- Implement `workspace/dataset_builder.py` to emit the schema
- Align timings to a consistent unit (seconds recommended)
- Map all note types to a fixed enum
- Document train/val split strategy (by song, not by random rows)
- Produce a small sample export for inspection

Example event:

```json
{"time": 1.23, "type": "DON"}
```

## Output

- `workspace/dataset_builder.py`
- `reports/unified_dataset.md` (schema, counts, split plan, sample rows)

## Success Criteria

- Schema is documented and used consistently.
- Builder runs end-to-end on the full dataset.
- Sample export reviewed; no silent data loss.

## Scope

Do **only** this step. Audio feature extraction is STEP_07. No training.
