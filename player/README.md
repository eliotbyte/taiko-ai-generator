# Chart player and generator

## Compare (`compare.html`, local only, not in the build)

Plays a song with the original chart (top lane) and the generated one (bottom lane), with optional hit sounds.

1. Generate charts: `docker compose run --rm train-gpu python workspace/slotnet/generate.py --ckpt <best.pt>`
   (writes `workspace/train/outputs/slotnet/golden/`; another folder can be set with `TAIKO_GOLDEN_DIR`).
2. `npm install && npm run dev` → http://localhost:5173/compare.html (Node 18+).

Keys: Space — play/pause, ← → — seek 5 s, 1–4 — difficulty.

## Generate (`index.html`)

Drop any track: everything runs in the browser (a Web Worker with onnxruntime-web, WebGPU or WASM). Out of the box it
cuts the track, picks the genre, the star level of every difficulty and whether there is an Ura, and generates all
difficulties; the title, artist, genre, star levels, Ura, the cut and the tempo can then be changed by hand. The
download is one `.zip` with a `.tja` with every difficulty (gogo time, demo start, score values) and the cut audio as
Ogg Vorbis, loudness-matched (`zip.ts`, stored entries; `ogg.ts`, the reference encoder built to WASM by
`wasm-media-encoders`, MIT, loaded on the first download).

The page is a sequence of screens (any of them can start over with a new track): the track → the part to play
and its tempo (drag the edges of the cut on the waveform, they snap to beats; the wheel zooms, shift+wheel pans; the fade-out is
drawn; click to listen; the tempo line opens an editor: BPM, half/double, note shift) → the chart
(difficulty cards, stars, playback with the hit sounds; regenerated when the cut or tempo changed) → title, artist and
genre → download of the archive. Font: Baloo 2 (OFL, `@fontsource/baloo-2`).

1. Export the models once:
   `python workspace/slotnet/export_onnx.py --ckpt <cascade best.pt> --meta <meta best.pt> --out player/public/model`
   (encoder, context and meta ONNX graphs, mel filterbank, style/post-processing tables; checks ONNX against PyTorch).
2. `npm run dev` → http://localhost:5173/. `?src=<url>` loads a track by URL, `?backend=wasm` skips WebGPU.

Pipeline (`src/gen/`): decode → mono 22.05 kHz → log-mel as in training (`mel.ts`) → constant BPM, beat phase and
downbeat, beats followed where the tempo drifts or changes between sections (`tempo.ts`; the TJA gets a #BPMCHANGE where a measure's tempo changes) → cut of a long track to at most 2:15 on a section boundary (`trim.ts`) → audio encoder once
per cut → song metadata from beat-pooled features: gogo, demo start, genre, levels, Ura (`meta.ts`, `meta.onnx`) →
MaskGIT decoding per difficulty, hardest first, each easier difficulty given the chart of the one above it
(`engine.ts`, `decode.ts`) → the post-processing of `generate.py` (`post.ts`) → TJA (`tja.ts`). Changing the stars of a
difficulty regenerates it and the easier ones below it. A difficulty takes ~3 s with WebGPU, ~40 s with WASM.

`npm run build` writes the generator as a static site to `dist/` (relative paths; `generate.html` there only
redirects to the root, so old links keep working). Multi-threaded WASM needs cross-origin isolation
(COOP/COEP headers, set for `dev` and `preview`); without it WASM runs on one thread.

Difficulty icons: put your own images in `player/public/course-icons/` as `easy`, `normal`, `hard`, `oni`, `ura`
(`.png`, `.webp` or `.svg`) to replace the drawn ones. The folder is git-ignored.
Hit sounds: `player/public/sfx/don.wav` and `ka.wav` replace the synthesised hits when they are there (that folder,
like `course-icons/` and `brand/` with the site icon and mascot, is git-ignored).
