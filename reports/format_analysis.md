# Format Analysis — STEP_03

**Date:** 2026-06-17  
**Dataset:** `dataset/ESE` (3,048 `.tja` files)  
**Script:** `workspace/analyze_tja_format.py` → `reports/format_analysis_data.json`  
**Samples:** 35 files inspected; full corpus scanned for frequencies  
**Snippets:** `workspace/format_samples/`

## Objective

Document `.tja` format as used in ESE so a developer can implement a parser (STEP_05) and design ML tokenization — especially **multi-difficulty** charts for cascaded generation.

## Methodology

- Parsed 3,048 files read-only: encodings, metadata keys, `COURSE` names, in-chart commands, note-character frequencies.
- Deep-read 35 diverse samples (all 11 packs + Dan/Tower/medley/branch/BPM-change edge cases).
- Cross-checked against [TJAPlayer3 spec](https://iepiweidieng.github.io/TJAPlayer3/tja/), [Better-taiko-web wiki](https://github.com/269Seahorse/Better-taiko-web/blob/master/TJA-format.mediawiki), STEP_02 parser notes.

---

## 1. File basics

| Property | ESE finding |
|----------|-------------|
| Extension | `.tja` only |
| Encoding | **UTF-8 with BOM** (3,047/3,048); 1 plain UTF-8 |
| Line endings | CRLF or LF (both) |
| Comments | `//` to end of line (common in Namco charts, e.g. measure numbers) |
| File marker | `//TJADB Project` first line on most ESE files |

**Parser requirement:** try `utf-8-sig` first, fallback `cp932` for legacy fan charts (none required in ESE, but spec allows Shift-JIS).

---

## 2. File structure (top level)

A `.tja` file has two regions:

```
[GLOBAL HEADER]     ← song-level metadata (TITLE, BPM, WAVE, …)
[COURSE BLOCK]*     ← repeated per difficulty
```

Each **course block**:

```
COURSE:<name>
LEVEL:<int>
[per-course metadata: BALLOON, SCOREINIT, …]
#START
  … notation …
#END
```

**ESE:** 2,908/3,048 files contain **multiple** `COURSE` blocks in one file (same `WAVE:`, shared song header). Typical order: `Oni` → `Hard` → `Normal` → `Easy` (not strict — `Edit` often first).

### Course names in ESE

| `COURSE` value | Course blocks | Notes |
|----------------|--------------:|-------|
| Easy | 2,822 | Standard |
| Normal | 2,812 | Standard |
| Hard | 2,881 | Standard |
| Oni | 2,834 | Standard demon |
| Edit | 386 | Editor / special; often **denser than Oni** |
| Dan | 100 | Dandojo medley (`#NEXTSONG`) |
| Tower | 20 | Taiko Towers; heavy `#BPMCHANGE` |
| `0`, `1`, `2`, `3` | 114 | **Ura / hidden** style (e.g. `Tonde Mite.tja`) |
| `easy`/`normal`/`hard` | 3 | Typo variants — treat case-insensitive |

**ML v0 recommendation:** train on `Easy` / `Normal` / `Hard` / `Oni` only; hold out `Edit`, `Dan`, `Tower`, numeric ura for later.

---

## 3. Global metadata (header)

Keys observed in ESE (frequency of 3,048 files):

| Key | Count | Meaning |
|-----|------:|---------|
| `TITLE` | 3048 | Song title |
| `BPM` | 3048 | **Initial** BPM (float allowed, e.g. `159`) |
| `WAVE` | 3048 | Audio filename relative to `.tja` dir |
| `OFFSET` | 2948 | Seconds: time of **first beat** vs start of audio (often negative) |
| `DEMOSTART` | 3047 | Preview start (seconds) |
| `SUBTITLE` | 3046 | Artist / source (`--Artist/Series`) |
| `TITLEJA` / `TITLEZH` / `TITLEKO` | 2881 / 1193 / 754 | Localized titles |
| `SUBTITLEJA` / `SUBTITLEZH` | 2065 / 719 | Localized subtitles |
| `SCOREINIT` / `SCOREDIFF` | 2780 / 2776 | Scoring constants (per course too) |
| `BALLOON` | 2280 | Per-course balloon hit counts (comma list) |
| `SCOREMODE` | 39 | Alternate scoring |
| `LIFE` | 19 | Tower life |
| `EXAM1`–`EXAM3` | 48 | Dan exam thresholds |
| `STYLE` | 90 | Visual style hint |

**Not seen in ESE:** `LYRICS:` file reference (0 files).

Per-course metadata repeats after each `COURSE:` — `LEVEL`, `BALLOON`, `SCOREINIT`, `SCOREDIFF` can differ per difficulty.

---

## 4. Note / event representation

### 4.1 Notation model

Between `#START` and `#END`, chart is **measure-oriented text**:

- Each **line** = one or more note slots within the current measure fragment.
- **Comma `,`** at end of line (before newline) = **end of measure**.
- Each **character** in `0-9`, `A`, `B`, `F` = one temporal slot in that row.

Digits are **not** milliseconds — they are **positions inside a measure grid**. Absolute time requires BPM + measure state + `#MEASURE` + `#BPMCHANGE` + `#DELAY` + `OFFSET`.

### 4.2 Note type characters (used in ESE)

| Char | Type | Count in corpus | Role |
|------|------|----------------:|------|
| `0` | Rest | 10,564,176 | Empty slot |
| `1` | Don | 2,524,102 | Red center |
| `2` | Ka | 1,538,618 | Blue rim |
| `3` | Big Don | 281,502 | Finisher don |
| `4` | Big Ka | 168,411 | Finisher ka |
| `5` | Roll start | 110,344 | Drumroll begin |
| `6` | Big roll start | 63,570 | Big drumroll |
| `7` | Balloon start | 71,082 | Balloon |
| `8` | Roll/balloon end | 143,615 | End marker |
| `9` | Big balloon start | 60,072 | Big balloon |
| `A` | Don (2P) | 144,382 | Multiplayer hands |
| `B` | Ka (2P) | 78,378 | Multiplayer hands |
| `F` | Hidden | 11,351 | Miss doesn't count as bad |

**Not in ESE:** `#SENOTECHANGE` (switch to sen notes) — 0 occurrences.

Rolls/balloons: `5`…many `0`…`8` on same or following rows; balloon hits encoded in `BALLOON:` list (parser must count hits between `7`/`9` and `8`).

### 4.3 In-chart commands (ESE frequency)

| Command | Occurrences | Effect |
|---------|------------:|--------|
| `#GOGOSTART` / `#GOGOEND` | 11,161 / 11,061 | Go-Go Time section (score multiplier) |
| `#MEASURE n/d` | 4,216 | Time signature (default 4/4) |
| `#BPMCHANGE val` | 3,833 | New BPM mid-chart (1,073 files) |
| `#SCROLL val` | 3,716 | Scroll speed multiplier |
| `#BARLINEOFF` / `#BARLINEON` | 2,261 / 1,716 | Hide/show bar lines |
| `#BRANCHSTART` / `#BRANCHEND` | 258 / 231 | Skill-branch sections (262 courses) |
| `#N` / `#E` / `#M` | 258 each | Branch path notation |
| `#SECTION` | 188 | Section marker (with branches) |
| `#DELAY sec` | 108 | Time shift (dan medleys) |
| `#NEXTSONG …` | 100 | Medley: next song metadata + offset |
| `#LYRIC text` | 31 | Inline lyric (not LYRICS file) |
| `#LEVELHOLD` | 8 | Rare |
| `#SCROL` | 2 | **Typo** for `#SCROLL` |

**Not in ESE:** `#P1` / `#P2` player-split notation (0).

### 4.4 Timing conversion (for ML)

To get **absolute milliseconds** per note (TaikoMapper-style):

1. Start from `OFFSET` (seconds → ms).
2. Walk measures in order; track current BPM (from header + `#BPMCHANGE` stack).
3. Track `#MEASURE num/den` — defines beats per measure.
4. For each row before `,`: divide measure duration by **number of character positions** in row(s) since last `,` to get slot width.
5. Apply `#DELAY` at point of appearance.
6. `#SCROLL` / `#GOGOSTART` affect gameplay only — optional for note timing.

**Snap grid simplification (recommended for v0):** quantize to 1/4-beat snaps like TaikoMapper (`snap_ms = (60000/BPM) / 4`), map each non-zero char to nearest snap. Requires handling variable BPM.

---

## 5. Multi-difficulty relationship (critical for cascade ML)

### 5.1 Same file, aligned structure

Difficulties in one file share:

- Same `WAVE:`, `BPM`, `OFFSET`, `DEMOSTART`
- Often **identical measure count** (comma count per course)

Example — `wonderful ROUTINE.tja`:

| Course | Non-zero notes | Measure commas |
|--------|---------------:|---------------:|
| Oni | (longest) | ~same |
| Hard | medium | ~same |
| Normal | lower | ~same |
| Easy | lowest | ~same |

Example — `INSPION.tja`:

| Course | Notes | Commas |
|--------|------:|-------:|
| Oni | 1117 | 96 |
| Hard | 727 | 96 |
| Normal | 429 | 96 |
| Easy | 305 | 96 |

**Pattern:** higher diff = **more notes in same measure grid** — not a separate rewrite from scratch. Supports cascade: Easy ⊂ Normal ⊂ Hard in **timing alignment**, with added/changed notes.

### 5.2 Exceptions

- `Edit` can exceed Oni density (`4+1 no Sorezore no Mirai.tja`: Edit 1659 notes vs Oni 999).
- Some songs only have 2 courses (`10 Little Indians.tja`: Easy + Hard only).
- `Medaka no Kyoudai.tja`: comma count drifts slightly across diffs (82–86) — measure splits differ.
- Branches (`#BRANCHSTART`) add alternate paths — 262 courses; parser must pick one path or encode all.

### 5.3 Standard difficulty order in arcade Taiko

Japanese: かんたん (Easy) → ふつう (Normal) → むずかしい (Hard) → おに (Oni).  
ESE files often list **Oni first** in file — parser should index by `COURSE` name, not file order.

---

## 6. Edge cases with examples

| Case | Example path | Handling |
|------|--------------|----------|
| Multi-course single file | `01 Pop/true blue.tja` | 4× `#START`/`#END` blocks |
| Inline comments | `09 Namco Original/mint tears.tja` | Strip `//…` before parse |
| Skill branches | `mint tears.tja`, `Yozakura Shanikusai.tja` | `#BRANCHSTART p,70,85` + `#N`/`#E` paths |
| Variable BPM | `10 Taiko Towers/Taiko Tower 1 Ama-kuchi.tja` | Many `#BPMCHANGE` per measure |
| Dan medley | `11 Dan Dojo/.../Nijiiro 2022 Fifth Kyuu.tja` | `#NEXTSONG`, `#DELAY`, `COURSE:Dan` |
| Live medley | `08 Live Festival Mode/.../Debut Memorial Live.tja` | `#GOGOSTART` + long roll rows |
| Ura difficulties | `09 Namco Original/Tonde Mite.tja` | `COURSE:0`…`COURSE:3` after main diffs |
| Anomaly variant | `Yell Ex Machina (Anomaly).tja` | Separate file, not extra `COURSE` |
| Missing `OFFSET` | 100 files | Default `0` or infer from first note |
| Typo command | 2× `#SCROL` | Normalize to `#SCROLL` |
| Empty measures | `,` alone on a line | Valid |
| Hidden notes `F` | sparse | Include or filter for ML |
| 2P notes `A`/`B` | 144k+78k chars | Map to don/ka for single-player ML |

---

## 7. Parser design implications (STEP_05 preview)

### Must support

1. UTF-8 BOM detection.
2. Split on `COURSE:` → independent chart objects per difficulty.
3. Strip `//` comments.
4. Parse `#START`…`#END` notation into **event list** `(time_ms, note_type)` or snap grid.
5. Track `#MEASURE`, `#BPMCHANGE`, `#DELAY` state machine.
6. `BALLOON:` per course for balloon semantics.

### Can defer (v0)

- Full branch path selection (take `#N` path or longest path).
- `COURSE:Edit`, `Dan`, `Tower`, numeric ura.
- `#NEXTSONG` medley chaining.
- `A`/`B`/`F` fine distinctions (collapse to 1/2 or skip).
- `#SCROLL`, `#BARLINE*`, `#GOGO*` (metadata flags only).

### Recommended internal schema

```python
Song:
  title, bpm, wave, offset_sec, demostart_sec, …
  courses: list[Course]

Course:
  name: str          # Easy | Normal | Hard | Oni | …
  level: int
  balloon: list[int]
  events: list[NoteEvent]  # time_ms, type enum, flags

NoteEvent:
  time_ms: float
  type: DON | KA | DON_BIG | KA_BIG | ROLL_START | …
```

### Tokenization for ML (feeds STEP_06/09)

**Option A — Event sequence:** `(Δt, type)` tokens per course — best for cascade (prior course events as prefix).

**Option B — Snap grid:** fixed 1/4-beat vector per course — aligns with TaikoMapper; easy diff masking (non-zero ⊆ superset check).

**Cascade training:** pair `(audio, events_easy)` → train Easy; `(audio, events_easy, events_normal)` → Normal; etc.

---

## 8. Cross-difficulty generation fit

| Finding | Implication |
|---------|-------------|
| 95% multi-`COURSE` files | Native supervised cascade labels |
| Same comma count often | Shared measure timeline across diffs |
| Monotonic note density Easy < … < Oni (usually) | Density loss / constraint per stage |
| `Edit` ≠ harder Oni pattern | Exclude from cascade chain |
| Branches in 8.6% of courses | Exclude or flatten in v0 |

---

## 9. Open questions → STEP_04

- Exact % songs with full 4-tuple Easy/Normal/Hard/Oni.
- Quantify **timestamp overlap**: % Normal notes sharing snap with Easy.
- Distribution of `#BPMCHANGE` complexity — how many songs are fixed-BPM?
- `Edit` vs `Oni` correlation.

---

## 10. Sample files reviewed (35)

| Pack | Example file |
|------|--------------|
| 01 Pop | `1 2 3 Koi ga Hajimaru.tja`, `true blue.tja`, `Shin Zombie.tja` |
| 02 Anime | `1 Dream.tja`, `Zutto Zutto Tomodachi.tja`, … |
| 03 Vocaloid | `4+1 no Sorezore no Mirai.tja` (with Edit), … |
| 04 Children | `10 Little Indians.tja` (2 diffs only), … |
| 05 Variety | `INSPION.tja`, `Akeboshi Rocket.tja`, … |
| 06 Classical | `Air de Toreador.tja`, … |
| 07 Game Music | `A New Journey.tja`, … |
| 08 Live Festival | `Debut Memorial Live.tja` |
| 09 Namco Original | `wonderful ROUTINE.tja`, `mint tears.tja`, `Tonde Mite.tja` |
| 10 Taiko Towers | `Taiko Tower 1 Ama-kuchi.tja` |
| 11 Dan Dojo | `Nijiiro 2022 Fifth Kyuu.tja` |

---

## Next step

**STEP_04** — dataset statistics: multi-diff counts, note density ratios, BPM variability, snap-alignment metrics.
