# Taiko Dual Viewer

Compare **GT** (top lane) vs **model pred** (bottom lane) for golden play-test songs.

## Prereqs

1. Generate charts (v0.5 DON/KA AR, best ckpt):
   ```bash
   python workspace/generate_golden_charts.py --model v05
   ```
   Legacy m4 cascade: `python workspace/generate_golden_charts.py --no-genre`
2. Node 18+

## Run

```bash
cd player
npm install
npm run dev
```

Open http://localhost:5173 — pick track, difficulty, **Play demo**.

- Music syncs with `<audio>` element
- Optional don/ka SFX on **pred** notes (no input required)
- GT lane = copied official `.tja`, pred = latest golden manifest (v05 if present)
- v0.5 preds are **Normal** only — pick **Normal** in course dropdown

## Layout

```
[ menu: track | difficulty | play/stop ]
GT lane   (blue)  — ground truth chart
Pred lane (red)   — generated chart
```

Assets served via Vite middleware from `workspace/train/outputs/m4/golden/` and `dataset/ESE/`.
