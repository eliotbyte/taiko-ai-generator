# PROJECT_STATE.md

**Updated:** 2026-06-20 (evening)

## Flight log

**→ [`project/FLIGHT_LOG.md`](FLIGHT_LOG.md)** — хронология v0.5/v0.6, compare player, инциденты, метрики, next steps.

## Current training goal (product intent)

**Цель:** нейросеть генерирует **Normal** чарт для трека **как человек-маппер** — не просто попадание в ноты по слотам.

**Что значит «как человек»:**
- В разметке есть **идея на всю длину трека** — ритмический рисунок, который обыгрывает основную мелодию или ритм.
- Модель должна **понимать текущую мелодию** (audio → phrase-level coherence, не независимые слоты).
- При генерации можно задать **желаемую сложность** — у Normal она разная от трека к треку.

**Сложность Normal** (нормализованная метрика на трек, `difficulty_normal.json`):
- частота don/ka (density, NPS)
- чередование don↔ka (alternation)
- BPM pressure (плотность × tempo)
- syncopation, локальные всплески плотности

Модель при генерации получает **difficulty scalar** и должна контролировать плотность/сложность выходной разметки.

**Scope сейчас (v0.5):**
- только **DON/KA** (BIG → collapse); **rolls/balloons позже**
- sustain-chunks (roll/balloon spans) **исключены из train target**
- honest eval: **golden 10** holdout, GT vs pred, target **golden_f1 ≥ 0.30**, playable charts

**Не цель:** chunk val F1, slot spam, independent per-slot CE без структуры.

---

| Split | Count | Role |
|-------|------:|------|
| **Train** | ~**2428** songs | `select_m3_songs(split="train")` — model learns here |
| **Val** | ~**240** songs | `select_m3_songs(split="val")` — optional chunk/loss sanity only |
| **Holdout** | **50** songs | `test_holdout.json` → `all_holdout_ids` — **never in any train run** |
| **Golden** | **10** songs | `test_holdout.json` → `golden_ids` — **eval only**, not training |

**Golden purpose:** after training, run full-song inference on these 10 tracks → compare **GT vs pred** (F1, composition, web player). This is the honest deploy metric. Do not tune hyperparams on golden.

**Source:** `workspace/data/test_holdout.json` — `"rules": "Songs in test_ids are excluded from all training runs. golden_ids are the play-test subset. Do not tune on test."`

**Difficulty scores** (`difficulty_normal.json`) cover train+val+golden (~2546). Golden entries are for eval conditioning only — golden songs never enter `train_ds`.

**Chart boredom** (`boredom_normal.json`) — per-song metronome/repetition score (high = boring):
- Features: top bar motif %, Ka absence, alternation, on-beat placement, pattern entropy, IOI regularity
- Normalized: corpus p05 → 0, synthetic `don_every_slot` → 1 (deploy gate alongside golden F1)
- Scripts: `score_chart_boredom.py` (full GT corpus), `score_golden_boredom.py` (GT vs m4/v05/v07/v08 preds)
- Deploy: `deploy_score = golden_f1 × boredom_gate(boredom)` in `train_v07.py` / `train_v08.py`

---

## Current status

| Field | Value |
|-------|-------|
| Phase | **v0.6** — v0.5 AR + hygiene; Phase 2 sampling failed |
| Honest metric | **golden F1** (full-song inference, 10 holdout) — not chunk val F1 |
| Best deploy so far | **v0.5/v0.6** DON/KA AR: **golden_f1=0.407** @ ep1–3 |
| Latest | Phase 2 sampling exploded ep2+; **best ckpt = ep1** (DON metronome, ka=0) |
| Active code path | `train_v05.py`, `pipeline_v05.py`, player → `v05/golden/` |
| GPU | idle |

### Key lesson

M3 `val_f1≈0.61` was misleading; real golden ~**0.20**. Root cause: per-slot CE on fixed grid + rolls spam / train-eval gap. Chunk-level metrics lie.

---

## Experiment results

| ID | What | Status | best golden_f1 | Notes |
|----|------|--------|----------------|-------|
| M3 | 13-class cascade | ✅ done | ~0.20 | roll spam; deprecated for deploy |
| M5 | 3-class + broken weights | ⛔ stopped | 0.000 | REST floor crushed DON/KA |
| **v0.1** | Normal REST/DON/KA, no ref | ✅ done | **0.210** (ep5) | gate 0.25 not passed; `v01_grid.pt` |
| v0.2 | cross-diff ref (16× pairs) | 📝 code only | — | not trained; see `reports/v02_chart_transform.md` |
| v0.3 | past-chunk + GRU + overlap | ✅ done | 0.167 (ep1) | worse than v0.1; train/infer mismatch |
| **v0.4b** | AR tokens + full notation | 📝 superseded by v0.5 | — | code kept for reference |
| **v0.5** | DON/KA AR + difficulty | ✅ 30ep | **0.407** (ep3) | original run; ckpt lost, reproduced |
| **v0.6** | hygiene + Phase 2 sampling | ⚠️ partial | **0.407** (ep1) | sampling breaks ep2+; use `v05_best.pt` |

### v0.3 detail (finished 2026-06-19)

```
ep  1  golden=0.167  comp_bad=6/10
ep  5  golden=0.018
ep 30  golden=0.150  → best ckpt still ep1 (0.167)
```

### v0.1 detail

```
best golden=0.210 @ ep5  val_slot≈0.34  comp_bad=0/10
ckpt: workspace/train/outputs/v01/v01_grid.pt
```

---

## Commands (when ready to run)

### v0.4b AR (next train — **not started**)

```powershell
cd C:\eliotbyte\taiko
python -u workspace/train/train_v04.py --device auto --storage mmap --batch-size 8 --epochs 30
```

Log: `workspace/train/outputs/v04/train.log`  
Ckpt: `workspace/train/outputs/v04/v04_ar.pt`

### Previous (reference)

```powershell
# v0.1 (done)
python -u workspace/train/train_v01.py --device auto --storage mmap --batch-size 512

# v0.3 (done)
python -u workspace/train/train_v03.py --device auto --storage mmap --batch-size 64

# v0.2 (not run)
python -u workspace/train/train_v02.py --device auto --storage mmap --batch-size 512
```

### Golden eval / player

```powershell
python workspace/generate_golden_charts.py --model v05 --ckpt workspace/train/outputs/v05/v05_best.pt
cd player; npm run dev
# http://localhost:5173 — course Normal
```

---

## v0.4b architecture (current design)

```
audio slots (mel+onset, ≤2048) ──cross-attn──► TransformerDecoder (4L, d=256)
token prefix [BOS, GAP, DON, …, EOS]         ──causal──────► next token
grammar mask                                  ──logits──────► illegal = -inf
```

**Tokens:** DON, KA, DON_BIG, KA_BIG, ROLL_START, ROLL_BIG, ROLL_END, BALLOON + GAP_k  
**Inference:** one AR pass per full song (no chunk stitch)  
**Train:** one song = one sample; teacher forcing; Normal only  

Token lengths (no truncation @2048): Atarashii ~1100, Charlie Dash ~914, CRUXNAUT ~1653.

**Files:**

| Path | Role |
|------|------|
| `train/v04_labels.py` | 9-class grid remap |
| `train/v04_tokens.py` | gap+type codec |
| `train/v04_grammar.py` | legal-next mask |
| `train/v04_model.py` | `ARChartModel` ~5.3M |
| `train/v04_dataset.py` | full-song samples |
| `train/train_v04.py` | train loop |
| `inference/pipeline_v04.py` | full-song decode |
| `reports/v04_ar_transformer.md` | spec |

---

## Ideas & plans

### Near term (v0.4 track)

1. **Train v0.4b** — baseline vs v0.1 golden 0.210
2. **v0.4c prefix ref** — AR tokens from Easy/Oni as prefix → generate Normal (v0.2 in token space)
3. Scheduled sampling on decode from ep 6
4. Golden F1 still on DON/KA onsets; rolls tracked via composition_ok

### Medium term

| Idea | Why |
|------|-----|
| **Merge v0.2 + v0.4** | cross-diff ref + AR narrative in one decoder |
| **Section-chunked AR** | Oni 2000+ events; split by 7 sections |
| **GOGO/SCROLL tokens** | play feel; not in F1 yet |
| **Onset-first grid** | BCE onset + type head; simpler than full AR if v0.4 plateaus |

### Deprioritized / rejected

- M5 resume (broken weights)
- M3 13-class deploy
- v0.3 more epochs (structural train/infer mismatch)
- Rule-based NPS / onset subsampling cascade
- Trusting chunk val F1 as primary metric

### Player / tooling

- [x] Golden manifest + web player
- [x] Wire player to v0.5 golden preds (`v05/golden/`)
- [x] Regenerate golden preds with best ckpt (`v05_best.pt`)

---

## Artifacts

| Path | Notes |
|------|-------|
| `workspace/train/outputs/v01/v01_grid.pt` | **best golden so far** (0.210) |
| `workspace/train/outputs/v03/v03_context.pt` | context experiment (0.167) |
| `workspace/train/outputs/m3/m3_cascade.pt` | legacy trunk init |
| `workspace/train/outputs/v05/v05_best.pt` | **best deploy** golden_f1=0.407 |
| `workspace/train/outputs/v05/v05_donka_ar.pt` | same as best (final export) |
| `workspace/train/outputs/v05/v05_broken.pt` | bad ckpt — do not use |
| `workspace/train/outputs/v05/golden/` | GT + v0.5 preds for player |
| `workspace/train/outputs/v05/difficulty_normal.json` | per-song Normal difficulty |
| `workspace/data/test_holdout.json` | 50 holdout + 10 golden |
| `workspace/train/outputs/m4/golden/` | GT + M3 preds, manifest |
| `player/` | Vite player, roll/balloon rendering |

---

## Docs index

| Report | Topic |
|--------|-------|
| `reports/v01_grid_experiment.md` | 3-class Normal gate |
| `reports/v02_chart_transform.md` | cross-diff ref, 16× data |
| `reports/v03_song_context.md` | GRU + past chunk |
| `reports/v04_ar_transformer.md` | AR spec (v0.4b) |
| `reports/m4_golden_eval.md` | honest golden baseline |

---

## Next action

Fix train/infer gap **without** broken scheduled sampling: KA weight + grammar-only train, mask sustain loss (Phase 3). Deploy gate: F1 + ka_ratio + pattern diversity. See `project/FLIGHT_LOG.md`.
