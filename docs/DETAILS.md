# Taiko Chart Generator: details

[← Back](../README.md) · [Open the generator](https://eliotbyte.github.io/taiko-ai-generator/generate.html)

## What you get

- A `.zip` with the chart (`.tja`) and the cut audio (`.ogg`) side by side: unpack it into a folder of your game's
  song list.
- Easy, Normal, Hard and Oni, plus Ura when you want it; star levels you can raise or lower, each difficulty is
  generated again for its new level.
- Gogo time, the preview start and the genre, read from the audio.
- The tempo found by itself, following songs whose tempo drifts or changes; you can halve, double or type it.

Nothing is uploaded: the model runs on your machine (WebGPU, or multi-threaded WASM).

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

The generator page: export the models once (the exported browser models are already in `player/public/model`), then
open `generate.html`:

```bash
python workspace/slotnet/export_onnx.py --ckpt workspace/train/outputs/slotnet/cascade-v1/best.pt \
  --meta workspace/train/outputs/meta/meta-v1/best.pt --out player/public/model
cd player && npm install && npm run dev   # http://localhost:5173/generate.html
```

Compare generated charts with the originals: `http://localhost:5173` (same dev server).

Every push to `main` that changes `player/` rebuilds the page and publishes it on GitHub Pages
([workflow](../.github/workflows/pages.yml)).

The dataset (songs + TJA charts) is not part of this repository.

More: [`project/PROJECT_STATE.md`](../project/PROJECT_STATE.md), experiment log in
[`project/FLIGHT_LOG.md`](../project/FLIGHT_LOG.md).

---

<sub>A fan project, not affiliated with or endorsed by Bandai Namco. Taiko no Tatsujin is a registered trademark of
Bandai Namco Entertainment Inc.</sub>
