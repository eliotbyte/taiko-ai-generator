# SD inpaint LoRA (taiko strip charts)

Mel strip (`conditioning`) → chart strip (`target`) under `mask`.

## Dataset

Preferred: `workspace/train/datasets/sd_strip_slices` from `build_sd_strip_dataset.py`

```
conditioning/{uuid}.png   # mel  1024×128 (W×H)
target/{uuid}.png         # chart 1024×128
target/{uuid}.txt         # prompt (+ track XX%-YY%)
mask/{uuid}.png           # black=keep overlap, white=inpaint
```

No resize in the loader — size must already be 1024×128.

Legacy square `metadata.jsonl` datasets still load if present.

## Docker

```bash
docker compose build sd-inpaint-train

# base weights (~4GB) if missing
docker compose run --rm sd-inpaint-train \
  python workspace/sd_inpaint/download_base_model.py

# smoke
docker compose run --rm sd-inpaint-train \
  python workspace/sd_inpaint/train_lora.py \
    --data-dir workspace/train/datasets/sd_strip_slices \
    --pretrained workspace/sd_inpaint/models/sd15-inpaint \
    --output-dir workspace/sd_inpaint/outputs/strip_smoke \
    --width 1024 --height 128 \
    --max-train-steps 20 \
    --max-samples 64 \
    --save-every 20 \
    --loss-mode mixed

# full (also default compose command)
docker compose run --rm sd-inpaint-train

# kill
docker compose kill sd-inpaint-train
```

## Loss

| `--loss-mode` | meaning |
|---------------|---------|
| `full` | all latent pixels |
| `mask` | inpaint region only (old, drifts keep) |
| `mixed` | inpaint + `--outside-weight` × keep (default) |

## Contract

| tensor | source |
|--------|--------|
| target latents | `target/*.png` (chart) |
| masked latents | `conditioning/*.png` (**mel**) |
| mask | `mask/*.png` (white=inpaint) |
| prompt | `target/*.txt` |

Base: `stable-diffusion-v1-5/stable-diffusion-inpainting` (9-ch UNet).
