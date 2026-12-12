# Chart player

Plays a song with the original chart (top lane) and the generated one (bottom lane), with optional hit sounds.

1. Generate charts: `docker compose run --rm train-gpu python workspace/slotnet/generate.py --ckpt <best.pt>`
   (writes `workspace/train/outputs/slotnet/golden/`; another folder can be set with `TAIKO_GOLDEN_DIR`).
2. `npm install && npm run dev` → http://localhost:5173 (Node 18+).

Keys: Space — play/pause, ← → — seek 5 s, 1–4 — difficulty.
