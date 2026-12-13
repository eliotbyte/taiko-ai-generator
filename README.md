# taiko-ai-generator

Generates Taiko-style rhythm game charts (`.tja`) from a song's audio: every difficulty (Ura included), star levels,
gogo time, demo start and genre.

**Model (SlotNet):** log-mel CNN → bidirectional Transformer over a 12-ticks-per-beat grid, trained masked (MaskGIT)
and decoded iteratively, then post-processed into playable charts (DON/KA, big notes, rolls, balloons, repeated
measures). The teacher also uses frozen MERT-v1-95M features; the mel-only student distilled from it (13.7M
parameters) is as accurate and runs in the browser. Easier difficulties are generated from the chart of the next harder
one (course cascade); a small second model reads gogo time, demo start, genre, star levels and Ura from the audio.

## Usage

Training and generation run in Docker (GPU):

```bash
docker compose build train-gpu
docker compose run --rm train-gpu python workspace/slotnet/train.py --run-name my-run --masked --level --mert --style
docker compose run --rm train-gpu python workspace/slotnet/generate.py --ckpt workspace/train/outputs/slotnet/my-run/best.pt
```

Compare generated charts with the originals in the browser:

```bash
cd player && npm install && npm run dev   # http://localhost:5173
```

Generate charts for any track in the browser (WebGPU, or multi-threaded WASM): export the models once, then open
`generate.html`, drop a track, play it with the chart, download the `.tja` and the cut audio:

```bash
python workspace/slotnet/export_onnx.py --ckpt workspace/train/outputs/slotnet/cascade-v1/best.pt \
  --meta workspace/train/outputs/meta/meta-v1/best.pt --out player/public/model
cd player && npm run dev   # http://localhost:5173/generate.html
```

The dataset (songs + TJA charts) and the trained weights are not part of this repository.

More: [`project/PROJECT_STATE.md`](project/PROJECT_STATE.md), experiment log in [`project/FLIGHT_LOG.md`](project/FLIGHT_LOG.md).
