# Beat + genre preprocessing (Docker)

## Train / smoke (PyTorch + GPU)

RTX / CUDA via Docker Desktop GPU. Drop container anytime: `docker compose kill train-gpu`.

```bash
docker compose build train-gpu
docker compose run --rm train-gpu python -c "import torch; print(torch.cuda.get_device_name(0))"
docker compose run --rm train-gpu python -m pytest workspace/train/test_v09_tokens.py workspace/train/test_v09_eval.py workspace/train/test_v09_golden.py -q
docker compose run --rm train-gpu python workspace/train/train_v09.py --device cuda --epochs 1 --max-batches 2 --batch-size 2 --golden-every 1 --golden-limit 2
```

Smoke writes `workspace/train/outputs/v09/v09_smoke.pt` + `v09_smoke_report.json`.

## SD inpaint LoRA (mel → chart)

```bash
docker compose build sd-inpaint-train
docker compose run --rm sd-inpaint-train python workspace/sd_inpaint/download_base_model.py
docker compose run --rm sd-inpaint-train python workspace/sd_inpaint/train_lora.py \
  --data-dir workspace/train/datasets/sd_inpaint_split_w8 \
  --pretrained workspace/sd_inpaint/models/sd15-inpaint \
  --output-dir workspace/sd_inpaint/outputs/smoke \
  --max-train-steps 20 --max-samples 8 --save-every 20
```

Details: `workspace/sd_inpaint/README.md`. Kill: `docker compose kill sd-inpaint-train`.

## Beat This! eval

Optional — **beat-this runs on Windows** too (`pip install beat-this`).

```bash
python workspace/variable_bpm_eval.py --backends beat_this --sample 50 --merge --seed 42
```

## Genre chunks (Essentia MusiCNN)

**Windows CPU:** `docker compose run --rm genre-chunks ...`

**GPU (RTX etc.):** Docker Desktop → Settings → GPU enabled, then:

```bash
docker compose build genre-chunks-gpu
docker compose run --rm genre-chunks-gpu python workspace/build_genre_chunks.py --resume
```

Verify GPU inside container: should NOT see `libcudart.so.11.0: cannot open` in logs.

**Parallel CPU** (optional — heavy on CPU thermals):

```bash
docker compose run --rm genre-chunks python workspace/build_genre_chunks.py --resume --shard 0 --num-shards 4
python workspace/build_genre_chunks.py --merge-shards
```

**After genre build** — merge + section labels:

```bash
workspace\run_post_genre_merge.bat
```
Section output: `workspace/data/section_chunks.jsonl` (energy heuristic, ~15 min single worker).

Reports: `reports/variable_bpm_eval.md`, `reports/genre_chunks_stats.json`
