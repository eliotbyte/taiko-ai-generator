# Flight Log — Taiko chart training

Хронологический лог экспериментов, инфраструктуры и выводов.  
**Последнее обновление:** 2026-06-20

---

## 2026-06-20 — v0.5 build + compare + v0.6 hardening + Phase 2 (fail)

### Цель сессии

Поднять **v0.5** (DON/KA AR + difficulty conditioning), честный eval на **golden 10**, смотреть preds в **chart compare player**.

---

### v0.5 — что реализовано

| Компонент | Путь |
|-----------|------|
| Difficulty scoring | `workspace/train/score_chart_difficulty.py` → `outputs/v05/difficulty_normal.json` (2546 songs) |
| Dataset | `workspace/train/v05_dataset.py` — full-song tokens, sustain chunks excluded |
| Model | `workspace/train/v05_model.py` — cross-attn AR + difficulty scalar |
| Grammar | `workspace/train/v05_grammar.py` |
| Train | `workspace/train/train_v05.py` |
| Inference | `workspace/inference/pipeline_v05.py` |
| Golden export | `workspace/generate_golden_charts.py --model v05` |

**Vocab:** 37 tokens (BOS/EOS/PAD + DON/KA + GAP_0..31)

---

### v0.5 — первый полный train (30 ep, AMP, lr=3e-4)

```
best golden_f1 = 0.407 @ ep3 (ep5–9 tie)
ep30: loss=0.676, golden_f1=0.365
comp_bad = 0/10 все эпохи
vs v0.1 baseline 0.210 → ~2×
```

**Паттерн:** loss падает, golden F1 плато @ ep3 — классический train/infer gap (teacher forcing vs AR decode).

**Ckpt:** `workspace/train/outputs/v05/v05_donka_ar.pt` (best ep3 weights) — **позже потерян с диска**, остался только `v05_report.json`.

---

### Chart compare player

- `player/` — GT (top) vs pred (bottom), Normal course
- `player/vite-plugin-taiko-assets.ts` — auto-pick `v05/golden` if manifest exists, else `m4/golden`
- `workspace/generate_golden_charts.py --model v05` → `outputs/v05/golden/*_{gt,pred}.tja` + manifest

**Запуск:** `cd player; npm run dev` → http://localhost:5173, course **Normal**.

---

### Проблема: preds = ровный метроном

Сравнение pred vs GT на golden (10 songs):

| | pred (v0.5 decode) | GT Normal |
|--|-------------------|-----------|
| DON / KA | 3983 / **0** | 1986 / **1013** |
| unique measures | **28** / 1008 | **506** / 1112 |
| top pattern | `1000100010001000` ~99% тактов | разнообразные фразы |

**Диагноз:** модель декодит `GAP_3 → DON → GAP_3 → DON…` — попадает по **таймингу** (F1≈0.41), но **0 KA**, нет фраз. Не баг export/player — collapse в AR decode.

---

### Инцидент: bad checkpoint + invalid compare

После потери ep3 ckpt перетренировали 3 ep / 30 ep с AMP:

```
ep1 golden_f1=0.353 → ep2 loss=NaN / 9.8 → ep3+ golden_f1=0.007
pred: 100% DON metronome, ka=0
```

Compare показывал **мусорные preds** (F1=0.007 ckpt).  
**Действия:** `v05_donka_ar.pt` → `v05_broken.pt`, golden manifest помечен stale.

---

### v0.6 Phase 0 — training hygiene

Изменения в `train_v05.py`:

- default `--no-amp`, `lr=1e-4`, `grad_clip=0.5`
- skip batch только на **NaN/Inf** (не на loss>50 — убивает ep1 на random init, CE~60)
- per-epoch ckpt: `v05_ep{NN}.pt`, best: `v05_best.pt`
- golden eval: `ka_ratio`, `unique_bars`, `top_bar_pct` (`train/golden_pattern.py`)

**Smoke 3 ep (stable, no AMP):**

```
ep1 loss=2.09  golden_f1=0.312
ep2 loss=1.11  golden_f1=0.250
ep3 loss=1.04  golden_f1=0.406  ← воспроизвели старый best
```

Golden preds перегенерены. Compare снова валиден, но **ka=0, top=99%** — тот же collapse.

---

### v0.6 Phase 2 — scheduled sampling + grammar train + KA weight

**Добавлено:**

- Scheduled sampling: `p_teacher = max(0.1, 1 - (ep-1)/(epochs-1))`
- `--grammar-train` default True
- KA class weight ×2.0 в CE
- `--resume` для ckpt

**Run 1 (slow):** grammar mask Python loop 2048×/forward → **~60 min/ep**. Ep1: F1=0.355, ka=0, top=51%. Убит на ep2.

**Оптимизация:** vectorized `apply_grammar_mask_seq()` в `v05_grammar.py` → **~8 s/100 batches**, ~5 min/ep.

**Run 2 (668367, 10 ep, resume v05_ep01.pt):**

| ep | loss | golden_f1 | ka | top pattern | p_teacher |
|----|------|-----------|-----|-------------|-----------|
| **1** | 1.16 | **0.407** | 0% | DON 93% | 1.00 |
| 2 | 19M | 0.005 | **100%** | KA 99% | 0.89 |
| 3–10 | 140M–430M | ~0.005–0.007 | flip | collapse | ↓ |

**Best saved @ ep1** — Phase 2 sampling **взорвался** с ep2: loss → миллионы, модель флипнулась DON-only → KA-only.

**Вероятные причины:**

1. Scheduled sampling mix forward **без grammar** → illegal prefix → gradient explosion
2. KA weight ×2 + sampling → flip collapse в другую сторону
3. Нет skip batch при exploding loss после ep1

Golden preds перегенерены с `v05_best.pt` (ep1 weights).

---

### Текущие артефакты

| Path | Notes |
|------|-------|
| `outputs/v05/v05_best.pt` | **best deploy** golden_f1=0.407 @ ep1 (Phase 2 run) |
| `outputs/v05/v05_donka_ar.pt` | same weights (best loaded at end) |
| `outputs/v05/v05_ep01.pt` … `v05_ep10.pt` | per-epoch snapshots |
| `outputs/v05/v05_broken.pt` | collapsed ckpt, F1=0.007 — не использовать |
| `outputs/v05/v05_report.json` | Phase 2 history |
| `outputs/v05/golden/` | GT + pred .tja, manifest (from v05_best) |
| `outputs/v05/difficulty_normal.json` | 2546 songs |

---

### Выводы

1. **F1≠playability.** golden_f1=0.407 при DON-only metronome — метрика ловит timing, не паттерн.
2. **Chunk val врёт**, golden 10 — единственный honest metric (уже знали с M3).
3. **AMP + lr=3e-4** → NaN; **no-amp + 1e-4** стабильно.
4. **Scheduled sampling** в текущем виде **сломан** — нужен grammar на mix forward, медленный ramp, skip exploding batches.
5. **Следующий рычаг без sampling:** KA weight + grammar-only train + mask sustain loss (Phase 3), или phrase-level encoder (v0.7).

---

### Команды (актуальные)

```powershell
# Train (stable defaults)
python -u workspace/train/train_v05.py --no-amp --lr 1e-4 --batch-size 4 --epochs 15 --eval-every 1

# Golden export + compare
python workspace/generate_golden_charts.py --model v05 --ckpt workspace/train/outputs/v05/v05_best.pt
cd player; npm run dev
# http://localhost:5173 — course Normal
```

---

### Next (не сделано)

- [ ] Fix scheduled sampling (grammar on mix, slow ramp, loss guard)
- [ ] Phase 3: mask sustain loss instead of exclude chunks
- [ ] Richer deploy gate: F1 + ka_ratio + unique_bars (не только F1)
- [ ] Update player README / PROJECT_STATE tooling checkboxes

---

## 2026-12-12 — постмортем и чистка

- Найдена корневая причина всех неудач: время нот = `offset + chart_ms` (`chart_parser.py`), а `grid.offset_pad`
  дополнительно паддит аудио на |offset| → ноты на 2×|OFFSET| (1.5–4 с) раньше звука.
  Onset z-score в моменты нот: 0.39 как в пайплайне vs 1.31 после сдвига (20 train-песен).
- Также: `chunk_mel[:64]` покрывает 29–55% чанка; AR-модели видят 1 mel-кадр на слот.
- `git init`, снапшот всего кода (`9593699`), удалены SD-inpaint, датасеты, все чекпоинты, жанровые/стилевые признаки,
  версионный код v02–v10. План: `PLAN_2026-12.md`.

## 2026-12-12 — фикс OFFSET (шаг 2 плана)

- `chart_parser.py`: время = `-OFFSET + chart_ms` (секунды аудиофайла), BPM-таймлайн тоже.
- `grid.offset_pad` = `max(0, OFFSET)`: паддинг нужен только если первый такт до начала аудио (OFFSET > 0).
- Тест парсера `test_wonderful_routine` утверждал `time_ms < 0` — закреплял баг, исправлен.
- `unified.jsonl` перегенерирован (2737 песен, как раньше).
- Новый гейт `check_alignment.py` / `test_alignment.py`, 200 песен: **z_mean 2.03, 95% z≥1** (было ~0.4).
  Плохие — в основном BPM-change: снап в `build_snap_grid` теряет ноты / остаточный сдвиг 20–250 мс.
- `boredom/difficulty` scores не зависят от аудио — остаются валидными.
  `reports/variable_bpm_eval*` (beat tracking) считались против сдвинутых GT-долей — не доверять.
