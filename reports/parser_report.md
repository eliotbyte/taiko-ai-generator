# Parser Report — STEP_05

**Date:** 2026-06-17  
**Module:** `workspace/chart_parser.py`  
**Tests:** `workspace/test_chart_parser.py`  
**Validation:** `reports/parser_validation.json`

## Objective

Reliable `.tja` → timed note events parser for all ESE charts.

## Coverage

| Metric | Value |
|--------|------:|
| Files attempted | 3,048 |
| **Parse success** | **3,048 (100%)** |
| Failures | 0 |
| Course blocks parsed | 11,972 |

Success criterion (≥95%) met.

### Warnings (non-fatal)

| Bucket | Count | Cause |
|--------|------:|-------|
| `course Dan` | 594 | Medley `#NEXTSONG` (ignored in v0) |
| Standard courses | ~136 | Minor notation edge chars / empty segments |

Warnings do not fail parse; events still emitted.

---

## API

```python
from pathlib import Path
from chart_parser import parse_file, parse_string, overlap_at_ms, NoteType

result = parse_file(Path("dataset/ESE/.../song.tja"))
assert result.ok
song = result.song

song.metadata.bpm          # float
song.metadata.offset_sec   # float (added to all times)
song.metadata.wave         # audio filename

oni = song.course("Oni")
oni.events                 # list[NoteEvent], sorted by time_ms
oni.note_count             # non-rest events
oni.level                  # int | None
oni.balloon                # list[int]

for e in oni.events[:3]:
    e.time_ms              # absolute ms from audio start
    e.note_type            # NoteType enum (don, ka, roll_start, …)
    e.raw_char             # '1', '2', …
    e.gogo                 # in GO-GO section?
    e.scroll               # scroll multiplier at hit
    e.bpm                  # BPM at hit
```

### Types

- `ParseResult` — `.ok`, `.song`, `.errors`, `.warnings`
- `Song` — `.metadata`, `.courses`, `.course(name)`
- `Course` — `.events`, `.note_count`, `.balloon`, …
- `NoteEvent` — `.time_ms`, `.note_type`, flags
- `NoteType` — `don`, `ka`, `don_big`, `ka_big`, `roll_*`, `balloon_*`, `don_2p`, `ka_2p`, `hidden`

### Helpers

- `overlap_at_ms(lower, higher, tolerance_ms=5)` — cascade metric: % lower-diff note times found in higher diff

---

## Timing model

PyTaiko-compatible:

```
ms_per_measure = 60000 × (measure_num / measure_den) × 4 / bpm
slot_ms = ms_per_measure / chars_in_measure
time_ms = offset_sec×1000 + chart_ms_at_slot
```

Supported commands: `#MEASURE`, `#BPMCHANGE`, `#DELAY`, `#SCROLL`, `#GOGOSTART/END`, `#BRANCH*` (N-path only).

Deferred v0: `#NEXTSONG` medleys, `#P1/P2`, `#SENOTECHANGE`, balloon hit counting.

---

## Validation: cascade overlap (ms-based)

Shallow STEP_04 char-position overlap: **87%** Easy→Normal.

**Parser time overlap** (±5 ms tolerance):

| Pair | Median | Mean | N |
|------|-------:|-----:|--:|
| Easy ⊂ Normal | **95.2%** | 92.1% | 2,772 |

Confirms cascade training: Easy notes align to Normal timestamps, not just measure grid.

---

## Example output

`wonderful ROUTINE.tja` — see `reports/parser_example.json`.

| Course | Notes | Last event (ms) |
|--------|------:|----------------:|
| Oni | ~800+ | ~chart end |
| Easy | fewer | same timeline |

First Oni event at `offset` −1625 ms + chart position → negative `time_ms` before beat zero (expected).

---

## Spot checks (`test_chart_parser.py`)

- `wonderful ROUTINE.tja` — 4 courses, BPM 160, Oni denser than Easy
- `Together.tja` — empty Normal parses (0 notes)
- `INSPION.tja` — overlap > 50%

Run: `python workspace/test_chart_parser.py`

---

## Full dataset validation

```bash
python workspace/chart_parser.py
```

Writes `reports/parser_validation.json`, exits 0 if success ≥ 95%.

---

## Failure categories

None in ESE. Parser returns errors only for: unreadable file, missing BPM, no `COURSE` blocks.

---

## Next step

**STEP_06** — `dataset_builder.py`: unified JSON/parquet records `{audio_path, bpm, offset, courses: {Easy: events[], …}}` for training.
