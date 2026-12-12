# Flight Log — Taiko chart training

Хронологический лог экспериментов, инфраструктуры и выводов.  
**Последнее обновление:** 2026-12-12

---

## 2026-12-12 — перезапуск: данные, формат без потерь, SlotNet

### Данные
- **OFFSET-знак**: время ноты было `offset + chart_ms` при аудио, сдвинутом на −offset → все ноты всех прошлых
  экспериментов стояли на 2×|OFFSET| (1.5–4 с) раньше звука. Исправлено; onset z 0.39 → 2.03.
- **Команды внутри такта** (#BPMCHANGE/#DELAY/#SCROLL/#GOGO/#MEASURE) применялись в конце такта: 343 песни со
  сдвигом нот (медиана 0.31 с, p90 1.8 с). Теперь поток токенов, как в TJA.
- **Дубли id** в `unified.jsonl` (135 записей: кавер/оригинал в одной папке) — ключ кэша теперь из пути TJA.
- **Формат без потерь** `tickchart`: 48 тиков на целую ноту по собственным тактам курса, 10 классов (DON, KA,
  большие, роллы, шарики, END). Ноты вне сетки 0.11%, точный round trip у 99.75% курсов; ~10 «гиммик»-песен исключены.
  Сетка 1/16 теряла 3–5% нот (триоли), DON/KA-only — роллы, шарики и большие ноты.
- Гейт выравнивания на кэше (spectral-flux z ≥ 0.8 ≈ librosa z 1.0): исключено ~180/2737 песен.

### VRAM
Windows/WDDM молча уводит переполнение VRAM в общую RAM — обучение «висит». Теперь
`set_per_process_memory_fraction(0.9)` (OOM вместо тормозов) и лог `vram=` каждые 100 шагов.

### Модель и абляции (val 232 курса, 12k шагов; baselines: ритм-шаблон без аудио f1@K 0.632, onset 0.341)

| run | f1@K | decoded F1 | плотность | цвет (majority 0.699) |
|---|---|---|---|---|
| abl-base | 0.720 | — | — | 0.721 |
| abl-masked (MASK-вход + итеративная генерация) | 0.721 | 0.590 | 0.56 | 0.773 |
| abl-masked-lvl-aug (+LEVEL, аугментации) | 0.725 | 0.668 → **0.719** с калибровкой | 1.02 | 0.722 |
| big-v1 (CNN 32/64/128, d384×6, EMA, 20k) | 0.715 | 0.724 | 1.02 | 0.724 |

- Плато к ~3k шагов при любом размере: presence-лосс почти не падает даже на train → упор в информацию
  (аудио-признаки), а не в ёмкость. Type-лосс на train падает, на val нет → цвет переобучается.
- **Потолок цвета**: у одного автора в Hard и Oni одной песни цвет совпадающей ноты одинаков лишь в ~80%.
- **Декодирование**: итеративное «где» коммитит паузы первыми и недоставляет нот (плотность 0.74–0.82);
  гибрид «где» одним калиброванным проходом + итеративный тип — 0.719 при плотности 1.02.
  Калибровка доли KA — хуже (цвет 0.53), сэмплирование (T 0.5/1) — хуже по F1 и реализму.
- **Реализм** (`error_analysis.py`): модель тянется к долям (Easy 97% нот на долях против 85% у GT, Normal
  90/73), корреляция плотности по 4 долям 0.4–0.6. Калибровка плотности по группам долей: posTV 0.133 → 0.073
  ценой −0.024 F1 — включена в генераторе по умолчанию.

### Holdout (big-v1, 50 песен / 193 курса)
decoded F1 **0.741** (Easy 0.693, Normal 0.716, Hard 0.762, Oni 0.791), плотность 0.98, цвет 0.696 (majority 0.665).

### Прочее
- `player/`: тот же баг OFFSET и команд в такте, плюс ноты всех веток складывались. Парсер переписан, сверен
  с Python на 400 песнях. Генератор пишет `outputs/slotnet/golden/` — плеер берёт его по умолчанию.
- `tempo.py`: BPM точно 85% (98.7% с точностью до октавы), сетка пригодна в 79%, сильная доля ~48%.
- `export_onnx.py`: int8 7 МБ, расхождение с PyTorch < 0.008.

### Дальше
Самый вероятный рычаг — аудио-признаки: предобученный музыкальный энкодер (MERT и т.п.) или разделение на
стемы (барабаны/вокал). Требует скачивания весов.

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

## 2026-12-12 — роллы и MERT

- **Роллы/шарики** генерировались, но рваными: 33% роллов сразу продолжались таким же (у людей 5%), 46% короче доли
  (13%), медиана 1.25 доли (2.4). `generate.consolidate_sustains` склеивает фрагменты (зазор ≤ 1 доли) и превращает
  роллы < ½ доли в удар; `max_roll_beats` 4→8. После: 1180 роллов / 530 шариков, медиана 2.5 доли
  (GT: 1302 / 673, 2.4).
- **MERT-v1-95M** (m-a-p, rev `12af15f`, HF cache в `workspace/cache/hf`), замороженный, 75 Гц.
  Линейные пробы по слоям (160/60 песен, `reports/mert_probe.json`, к признакам добавлены one-hot сложности и
  позиции в доле, AP на сбалансированной выборке): только сложность+позиция 0.928, mel ±2 кадра 0.943,
  MERT 1 кадр 0.950–0.955 (все слои почти равны). Цвет AP: 0.39 / 0.43 / ~0.48.
- Кэш слоёв 4 и 8: `slotnet/mert_cache.py`, 2737 песен, 18 мин, 68 ГБ (`workspace/cache/mert`).
  Модель: `--mert` → смесь слоёв через softmax, ±1 кадр MERT на тик, MLP, прибавляется к mel-ветке.
- `mert-v1` = настройки big-v1 + `--mert`, 14.3M параметров, ~50 с на 100 шагов. Лучший шаг 12k.
  Holdout, 193 курса:

  | | f1@K | dec f1 global | dec f1 group | posTV group | densCorr | color |
  |---|---|---|---|---|---|---|
  | big-v1 | 0.731 | 0.741 | 0.714 | 0.072 | 0.515 | 0.696 |
  | mert-v1 | **0.741** | **0.745** | **0.720** | **0.067** | **0.533** | 0.695 |

  Небольшой стабильный прирост по расстановке нот, цвет без изменений. Плато по-прежнему около 12k шагов.
  Вывод: аудио-признаки — не главный ограничитель. Дальше смотреть на неоднозначность разметки (цвет, выбор
  нот внутри такта) и на условие по стилю/автору.
- Чарты в плеере перегенерированы с `mert-v1`.

## 2026-12-12 — барабаны (Demucs), стиль, баланс нот

- **Demucs htdemucs** (`slotnet/drums_cache.py`, `--subset probe`): барабанная дорожка → log-mel на сетке mel.npy,
  220 песен, ~0.5 песни/с (вся база ~1.6 ч). Пробы (`slotnet/drums_probe.py`, `reports/drums_probe.json`),
  наличие / цвет AP: mel 0.940 / 0.426, drums 0.938 / 0.460, mel+drums 0.943 / 0.451. Слабее MERT (цвет ~0.48) —
  полный прогон и вход в модель отложены.
- **Условие по стилю** (`--style`): 6 чисел чарта (плотность, доля KA, 8-х, 16-х, больших, роллов) — в обучении из
  GT с 20% dropout, при генерации медианы по course:level из чекпоинта (`--style default|oracle|none`,
  `--style-set`). `style-v1` = mert-v1 + `--style`, 14.4M, 16k шагов, лучший 12k. Holdout:
  oracle dec f1 0.754, default 0.744, none 0.745 (mert-v1 0.745). KA default 0.22 при GT 0.34
  (Easy 0.04 / 0.25). Модель условие почти игнорирует — argmax всё равно уходит в DON.
- **Постобработка в generate** (`--raw` выключает): `drop_adjacent` — из двух ударов в соседних тиках оставляет
  более уверенный (были в 35/50 Oni-чартах, у людей 4/50); `rebalance` — перекрашивает ближайшие по p_type удары до
  доли KA (медиана course:level) и больших (среднее course:level по train), роллы → шарики до 35%.
  Holdout 51 песня: KA 0.22/0.29/0.38/0.44 (GT 0.26/0.30/0.37/0.44), большие 15/11/7/5% (GT 18/14/9/6%).
- Открыто: роллов+шариков мало (Oni 4.8 на чарт, GT 8.0); повторов тактов на Hard/Oni мало (3–4% vs 5–8%),
  на Easy много (27% vs 12%).
