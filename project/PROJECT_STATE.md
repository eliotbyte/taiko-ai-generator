# PROJECT_STATE.md

**Updated:** 2026-12-12

## Current status

| Field | Value |
|-------|-------|
| Phase | Шаг 3–4 плана [`PLAN_2026-12.md`](PLAN_2026-12.md): базовая модель есть, идёт работа над качеством |
| Data | Время нот верно (OFFSET-знак и команды внутри такта исправлены), формат без потерь — `tickchart` (12 тиков на долю, 10 классов) |
| Best model | `workspace/train/outputs/slotnet/big-v1/best.pt` (13.2M, step 12000): holdout decoded F1 **0.741** (Easy 0.69 … Oni 0.79) |
| Charts | `workspace/train/outputs/slotnet/golden/` — 50 holdout-песен, GT vs pred, смотреть в `player/` |
| Next action | Аудио-признаки сильнее mel-CNN с нуля (предобученный энкодер / разделение источников) — нужны скачивания весов, решение за пользователем |

## Как это работает

```
TJA ──chart_parser──> такты ──tickchart──> сетка 48/целую ноту на курс (10 классов)
аудио ──librosa──> log-mel 80 × 10 мс
         │
SlotNet: 2D-CNN по mel → признак кадра у каждого тика (±20 мс) + позиция в доле, доля в такте,
         BPM, курс, LEVEL, известные метки (MASK) → Transformer по тикам → presence + тип (9 классов)
         │
Генерация: один проход «где» (порог, калиброванный под ожидаемое число нот в группе долей),
           затем 8 итераций «какая» (MaskGIT: самые уверенные решения фиксируются первыми)
         │
tickchart.to_tja → .tja (тот же темп-мап, что у песни)
```

## Сплиты

| Split | Count | Source |
|-------|------:|--------|
| Train | 2406 песен / 9333 курса | `slotnet.dataset.select(rows, "train")`, без holdout |
| Val | 237 / 925 (оценка на 60 песнях) | `split == "val"` |
| Holdout | 51 / 193 | `workspace/data/test_holdout.json`, никогда в train |
| Исключено | ~180 песен z<0.8, ~30 курсов (round trip / ноты вне сетки) | `slotnet.dataset.Z_MIN`, `course_ok` |

## Код

| Path | Role |
|------|------|
| `workspace/chart_parser.py` | TJA → события; время на шкале аудио (первый такт в −OFFSET) |
| `workspace/tickchart.py` | формат без потерь: сетка тиков по тактам курса, запись обратно в TJA (`to_tja`) |
| `workspace/slotnet/` | `cache.py` (mel + сетки), `dataset.py`, `net.py`, `train.py`, `evaluate.py`, `eval_ckpt.py`, `error_analysis.py`, `generate.py`, `export_onnx.py` |
| `workspace/tempo.py`, `eval_tempo.py` | BPM/фаза/сильная доля по аудио (для песен без TJA) |
| `workspace/check_alignment.py`, `check_tickchart.py` | гейты данных |
| `player/` | GT vs pred в браузере: `npm --prefix player run dev` → http://localhost:5173 |

Обучение — только в Docker: `docker compose run --rm train-gpu python workspace/slotnet/train.py ...`

История: [`FLIGHT_LOG.md`](FLIGHT_LOG.md), отчёты в `reports/`.
