# PROJECT_STATE.md

**Updated:** 2026-12-12

## Current status

| Field | Value |
|-------|-------|
| Phase | **Перезапуск** — см. [`PLAN_2026-12.md`](PLAN_2026-12.md) |
| Blocker | Рассинхрон нот и аудио на 2×\|OFFSET\| во всём пайплайне (`chart_parser.py` + `grid.offset_pad`) |
| Next action | Шаг 2 плана: исправить время в парсере, перегенерировать `unified.jsonl`, автотест выравнивания |
| Models | Нет. Все чекпоинты v0.1–v0.10 и SD LoRA удалены (обучены на сдвинутых данных) |

## Цель

Модель генерирует чарт (сначала Normal, затем все курсы) для трека «как человек-маппер»:
ноты на музыкальных событиях, осмысленное DON/KA, фразы, управляемая сложность.

## Сплиты

| Split | Count | Source |
|-------|------:|--------|
| Train | ~2428 | `train/songs.py` `select_m3_songs(split="train")` |
| Val | ~240 | `select_m3_songs(split="val")` |
| Holdout | 50 | `workspace/data/test_holdout.json` → `all_holdout_ids`, никогда в train |
| Golden | 10 | `test_holdout.json` → `golden_ids`, подмножество holdout для прослушивания |

## Что осталось в коде

| Path | Role |
|------|------|
| `workspace/chart_parser.py`, `dataset_builder.py` | TJA → `data/unified.jsonl` (**с багом OFFSET**) |
| `workspace/train/grid.py`, `features.py`, `dataset.py`, `chunk_cache.py` | сетка 1/16, mel, чанки (**offset_pad, обрезка mel до 64 кадров**) |
| `workspace/train/chart_boredom.py`, `score_chart_*.py`, `golden_pattern.py`, `metrics.py` | метрики: boredom, difficulty, onset F1 |
| `workspace/data/scores/` | `difficulty_normal.json`, `boredom_normal.json` по GT |
| `workspace/inference/` | `tja_export`, `beats` (beat tracking), `chart_composition` |
| `player/` | веб-плеер GT vs pred (ждёт новые preds) |

История экспериментов: [`FLIGHT_LOG.md`](FLIGHT_LOG.md), отчёты в `reports/`, старый код — в git-коммите `9593699`.
