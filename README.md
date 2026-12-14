<p align="center">
  <img src="docs/banner.webp" alt="Taiko Chart Generator: a song in, a Taiko chart out" width="100%" />
</p>

<h1 align="center">Taiko Chart Generator</h1>

<p align="center">
  Turn any song into a <b>Taiko no Tatsujin®</b> style chart. Drop a track, pick the part, play the chart in the page,<br />
  and download the chart with its audio, ready for your game's song list.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Easy_to_use-2b2540?style=for-the-badge" alt="Easy to use" />
  <img src="https://img.shields.io/badge/Every_difficulty,_Ura_too-2b2540?style=for-the-badge" alt="Every difficulty, Ura too" />
  <img src="https://img.shields.io/badge/Audio_+_chart-2b2540?style=for-the-badge" alt="Audio and chart" />
  <img src="https://img.shields.io/badge/Runs_in_your_browser-2b2540?style=for-the-badge" alt="Runs in your browser" />
</p>

<h2 align="center">
  <a href="https://eliotbyte.github.io/taiko-ai-generator/generate.html">▶ Generate a chart</a>
</h2>

<p align="center"><sub>Nothing is uploaded: the model runs on your machine (WebGPU, or multi-threaded WASM).</sub></p>

---

## What you get

- A `.zip` with the chart (`.tja`) and the cut audio (`.ogg`) side by side: unpack it into a folder of your game's
  song list.
- Easy, Normal, Hard and Oni, plus Ura when you want it; star levels you can raise or lower, each difficulty is
  generated again for its new level.
- Gogo time, the preview start and the genre, read from the audio.
- The tempo found by itself, following songs whose tempo drifts or changes; you can halve, double or type it.

## How it works

**Model (SlotNet):** log-mel CNN → bidirectional Transformer over a 12-ticks-per-beat grid, trained masked (MaskGIT)
and decoded iteratively, then post-processed into playable charts (DON/KA, big notes, rolls, balloons, repeated
measures). The teacher also uses frozen MERT-v1-95M features; the mel-only student distilled from it (13.7M
parameters) is as accurate and runs in the browser. Easier difficulties are generated from the chart of the next harder
one (course cascade); a small second model reads gogo time, demo start, genre, star levels and Ura from the audio.

## Run it yourself

Training and generation run in Docker (GPU):

```bash
docker compose build train-gpu
docker compose run --rm train-gpu python workspace/slotnet/train.py --run-name my-run --masked --level --mert --style
docker compose run --rm train-gpu python workspace/slotnet/generate.py --ckpt workspace/train/outputs/slotnet/my-run/best.pt
```

The generator page: export the models once, then open `generate.html`:

```bash
python workspace/slotnet/export_onnx.py --ckpt workspace/train/outputs/slotnet/cascade-v1/best.pt \
  --meta workspace/train/outputs/meta/meta-v1/best.pt --out player/public/model
cd player && npm install && npm run dev   # http://localhost:5173/generate.html
```

Compare generated charts with the originals: `http://localhost:5173` (same dev server).

The dataset (songs + TJA charts) is not part of this repository.

More: [`project/PROJECT_STATE.md`](project/PROJECT_STATE.md), experiment log in [`project/FLIGHT_LOG.md`](project/FLIGHT_LOG.md).

---

<sub>A fan project, not affiliated with or endorsed by Bandai Namco. Taiko no Tatsujin is a registered trademark of
Bandai Namco Entertainment Inc.</sub>
