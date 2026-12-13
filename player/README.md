# Chart player and generator

## Compare (`index.html`)

Plays a song with the original chart (top lane) and the generated one (bottom lane), with optional hit sounds.

1. Generate charts: `docker compose run --rm train-gpu python workspace/slotnet/generate.py --ckpt <best.pt>`
   (writes `workspace/train/outputs/slotnet/golden/`; another folder can be set with `TAIKO_GOLDEN_DIR`).
2. `npm install && npm run dev` → http://localhost:5173 (Node 18+).

Keys: Space — play/pause, ← → — seek 5 s, 1–4 — difficulty.

## Generate (`generate.html`)

Drop any track: everything runs in the browser (a Web Worker with onnxruntime-web, WebGPU or WASM).

1. Export the model once: `python workspace/slotnet/export_onnx.py --ckpt <mel-only best.pt> --out player/public/model`
   (encoder + context ONNX graphs, mel filterbank, style/post-processing tables; checks ONNX against PyTorch).
2. `npm run dev` → http://localhost:5173/generate.html. `?src=<url>` loads a track by URL, `?backend=wasm` skips WebGPU.

Pipeline (`src/gen/`): decode → mono 22.05 kHz → log-mel as in training (`mel.ts`) → constant BPM, beat phase and
downbeat (`tempo.ts`) → cut of a long track to at most 2:15 on a section boundary (`trim.ts`) → audio encoder once
per cut, MaskGIT decoding per difficulty (`engine.ts`, `decode.ts`) → the post-processing of `generate.py` (`post.ts`) → TJA
(`tja.ts`). BPM (×2 / ÷2), a half-beat grid shift and the cut can be corrected by hand. A difficulty takes ~3 s with
WebGPU, ~40 s with WASM.

`npm run build` writes a static site to `dist/` (relative paths). Multi-threaded WASM needs cross-origin isolation
(COOP/COEP headers, set for `dev` and `preview`); without it WASM runs on one thread.
