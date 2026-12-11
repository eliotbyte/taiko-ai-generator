#!/usr/bin/env python3
"""Train LoRA on SD1.5-inpaint: mel strip → chart strip under mask.

Critical: masked_image latents come from CONDITIONING (mel), not from target.

Default geometry matches ``sd_strip_slices``: **1024×128 (W×H)** —
``--width 1024 --height 128``. No resize; files loaded as-is.

Example (Docker)::

  docker compose run --rm sd-inpaint-train \\
    python workspace/sd_inpaint/train_lora.py \\
      --data-dir workspace/train/datasets/sd_strip_slices \\
      --pretrained workspace/sd_inpaint/models/sd15-inpaint \\
      --output-dir workspace/sd_inpaint/outputs/strip_run1 \\
      --width 1024 --height 128 \\
      --train-batch-size 4 \\
      --gradient-accumulation-steps 2 \\
      --max-train-steps 16000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from dataset import TaikoInpaintDataset, collate_fn


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Dataset root: target/ + conditioning/ + mask/ (or legacy metadata.jsonl)",
    )
    ap.add_argument(
        "--pretrained",
        type=Path,
        required=True,
        help="Local SD1.5-inpaint weights dir (download_base_model.py)",
    )
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--height", type=int, default=128)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument(
        "--resolution",
        type=int,
        default=0,
        help="Legacy square size. If >0, sets height=width=resolution.",
    )
    ap.add_argument("--train-batch-size", type=int, default=4)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=2)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--max-train-steps", type=int, default=16000)
    ap.add_argument("--lr-warmup-steps", type=int, default=200)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="fp16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataloader-workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument(
        "--loss-mode",
        choices=["full", "mask", "mixed"],
        default="mixed",
        help="full=all pixels; mask=inpaint only; mixed=mask + outside_weight*keep",
    )
    ap.add_argument(
        "--outside-weight",
        type=float,
        default=1.0,
        help="Keep-region loss weight when --loss-mode mixed (vs chart target)",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap for smoke tests (0 = all)",
    )
    return ap.parse_args()


def compute_loss(
    loss_map: torch.Tensor,
    mask_latent: torch.Tensor,
    *,
    mode: str,
    outside_weight: float,
) -> torch.Tensor:
    """loss_map / mask_latent: [B,1,H,W]."""
    if mode == "full":
        return loss_map.mean()
    if mode == "mask":
        denom = mask_latent.mean().clamp_min(1e-6)
        return (loss_map * mask_latent).mean() / denom
    # mixed: supervise inpaint + keep (keep should stay chart, not drift)
    keep = 1.0 - mask_latent
    denom_m = mask_latent.mean().clamp_min(1e-6)
    denom_k = keep.mean().clamp_min(1e-6)
    loss_m = (loss_map * mask_latent).mean() / denom_m
    loss_k = (loss_map * keep).mean() / denom_k
    return loss_m + float(outside_weight) * loss_k


def main() -> None:
    args = parse_args()
    if args.resolution and args.resolution > 0:
        args.height = args.resolution
        args.width = args.resolution
    if args.height % 8 or args.width % 8:
        raise SystemExit("height/width must be divisible by 8 (VAE)")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision if args.mixed_precision != "no" else "no",
        project_config=ProjectConfiguration(project_dir=str(args.output_dir)),
    )
    if args.seed is not None:
        set_seed(args.seed)

    pretrained = str(args.pretrained)
    load_kw = {"variant": "fp16", "torch_dtype": torch.float16}
    tokenizer = CLIPTokenizer.from_pretrained(pretrained, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        pretrained, subfolder="text_encoder", **load_kw
    )
    vae = AutoencoderKL.from_pretrained(pretrained, subfolder="vae", **load_kw)
    unet = UNet2DConditionModel.from_pretrained(pretrained, subfolder="unet", **load_kw)
    noise_scheduler = DDPMScheduler.from_pretrained(pretrained, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    dataset = TaikoInpaintDataset(
        args.data_dir, height=args.height, width=args.width
    )
    if args.max_samples and args.max_samples < len(dataset):
        dataset.rows = dataset.rows[: args.max_samples]

    if accelerator.is_main_process:
        print(
            f"dataset={args.data_dir} n={len(dataset)} "
            f"WxH={args.width}x{args.height} loss={args.loss_mode} "
            f"outside_w={args.outside_weight}",
            flush=True,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=1e-2,
    )
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    unet, optimizer, loader, lr_scheduler = accelerator.prepare(
        unet, optimizer, loader, lr_scheduler
    )
    vae.to(accelerator.device)
    text_encoder.to(accelerator.device)
    vae.eval()
    text_encoder.eval()

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    vae.to(dtype=weight_dtype)
    text_encoder.to(dtype=weight_dtype)

    vae_scale = vae.config.scaling_factor
    progress = tqdm(
        range(args.max_train_steps),
        disable=not accelerator.is_local_main_process,
        desc="train",
    )
    global_step = 0
    running = 0.0

    unet.train()
    while global_step < args.max_train_steps:
        for batch in loader:
            with accelerator.accumulate(unet):
                target = batch["target"].to(dtype=weight_dtype)
                conditioning = batch["conditioning"].to(dtype=weight_dtype)
                mask = batch["mask"]  # [B,1,H,W] float 0/1

                with torch.no_grad():
                    latents = vae.encode(target).latent_dist.sample() * vae_scale
                    cond_latents = (
                        vae.encode(conditioning).latent_dist.sample() * vae_scale
                    )

                    tokens = tokenizer(
                        batch["prompt"],
                        padding="max_length",
                        max_length=tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    )
                    encoder_hidden_states = text_encoder(
                        tokens.input_ids.to(accelerator.device)
                    )[0]

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=latents.device,
                    dtype=torch.long,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                mask_latent = F.interpolate(
                    mask.to(device=latents.device, dtype=latents.dtype),
                    size=latents.shape[-2:],
                    mode="nearest",
                )
                # 9-ch inpaint: noisy chart | mask | mel latents
                latent_model_input = torch.cat(
                    [noisy_latents, mask_latent, cond_latents], dim=1
                )

                model_pred = unet(
                    latent_model_input,
                    timesteps,
                    encoder_hidden_states,
                    return_dict=False,
                )[0]

                if noise_scheduler.config.prediction_type == "epsilon":
                    target_noise = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target_noise = noise_scheduler.get_velocity(
                        latents, noise, timesteps
                    )
                else:
                    raise ValueError(noise_scheduler.config.prediction_type)

                loss_map = (model_pred.float() - target_noise.float()) ** 2
                loss_map = loss_map.mean(dim=1, keepdim=True)
                loss = compute_loss(
                    loss_map,
                    mask_latent,
                    mode=args.loss_mode,
                    outside_weight=args.outside_weight,
                )

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                running += float(loss.detach().item())
                progress.update(1)
                if global_step % args.log_every == 0 and accelerator.is_main_process:
                    avg = running / args.log_every
                    running = 0.0
                    progress.set_postfix(
                        loss=f"{avg:.4f}", lr=lr_scheduler.get_last_lr()[0]
                    )

                if (
                    global_step % args.save_every == 0
                    or global_step >= args.max_train_steps
                ) and accelerator.is_main_process:
                    ckpt = args.output_dir / f"checkpoint-{global_step}"
                    ckpt.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(unet)
                    unwrapped.save_pretrained(ckpt)
                    print(f"saved {ckpt}", flush=True)

                if global_step >= args.max_train_steps:
                    break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final = args.output_dir / "lora_final"
        final.mkdir(parents=True, exist_ok=True)
        accelerator.unwrap_model(unet).save_pretrained(final)
        print(f"done -> {final}", flush=True)


if __name__ == "__main__":
    main()
