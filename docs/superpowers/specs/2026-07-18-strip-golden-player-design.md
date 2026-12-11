# Strip golden10 + vertical player — design

Date: 2026-07-18  
Status: approved in chat (ckpt subset B); awaiting file review

## Goal

1. Render golden 10 as full-width strip mel + GT chart (`strip_w32`).
2. Infer with strip LoRA (`strip_run1`) on windows; stitch preds to full-length charts.
3. Show results in the player: 3 vertical slots (mel / GT chart / pred), no mask; pred slot has ckpt dropdown.

## Out of scope

- Mask display
- Square `split_pair` golden rewrite
- Inferring all intermediate ckpts (only subset below)
- Second dropdown on GT slot (GT fixed)

## Checkpoints

From `workspace/sd_inpaint/outputs/strip_run1`:

- `4000`, `8000`, `12000`, `lora_final`

Default in UI / manifest: `lora_final`.

Infer hyperparams (match prior square infer unless noted): `steps=30`, `guidance=7.0`, `seed=42`.

## Asset layout

**Dir:** `workspace/train/outputs/v09/golden_strip/`

Per track (slug = song id with `/` → `__`):

| File | Role |
|------|------|
| `{slug}_sd_mel.png` | Full-width mel strip (W×128) |
| `{slug}_sd_chart.png` | Full-width GT chart strip (W×128) |
| `{slug}_sd_meta.json` | `layout: strip_split`, geometry |
| `{slug}_sd_caption.txt` | Prompt text |
| `{slug}_sd_pred_{ckpt}.png` | Stitched pred chart strip |
| `manifest.json` | 10 entries + `sd_preds` / `sd_pred_default` |

No full-track mask on disk. Overlap masks exist only during windowed infer (same as train: window 1024, overlap 256).

Square golden at `workspace/train/outputs/v09/golden/` stays untouched.

## Pipeline

### 1. Render strips

```bash
python workspace/render_sd_chart_images.py --preset strip_w32 \
  --layout strip_split \
  --source-manifest workspace/train/outputs/v09/golden/manifest.json \
  --golden-dir workspace/train/outputs/v09/golden_strip
```

Reuse existing audio/TJA resolution from golden manifest song list (same pattern as `strip_mock`).

### 2. Windowed infer + stitch

New script: `workspace/sd_inpaint/infer_strip_golden.py`

For each track × each ckpt:

1. Load mel + chart strips + caption.
2. Slice windows (W=1024, H=128, overlap=256) with train-compatible masks (inpaint region = non-overlap / center; keep overlap edges).
3. Run SD1.5 inpaint + LoRA adapter from `strip_run1`.
4. Stitch pred windows → full-width `{slug}_sd_pred_{ckpt}.png` (overlap: prefer later window or average — match `stitch_sd_slices.py` convention used for charts).
5. Update `manifest.json` `sd_preds` map and `sd_pred_default`.

Docker:

```bash
docker compose run --rm sd-inpaint-train \
  python workspace/sd_inpaint/infer_strip_golden.py \
    --golden-dir workspace/train/outputs/v09/golden_strip \
    --lora-root workspace/sd_inpaint/outputs/strip_run1 \
    --pretrained workspace/sd_inpaint/models/sd15-inpaint \
    --checkpoints 4000,8000,12000,lora_final
```

Reuse pipeline load / Peft attach patterns from `infer_golden.py`; do not call square full-image infer on strips.

### 3. Player

Point asset root at `golden_strip` (vite plugin / `TAIKO_GOLDEN_DIR`).

UI changes (`player/index.html`, `style.css`, `main.ts`, `sdImageOverlay.ts` as needed):

- Remove mask column from the SD panel.
- Layout: one column, three rows — mel → GT chart → pred.
- Pred column keeps `#sd-pred-ckpt` dropdown; options from `entry.sd_preds`.
- Hide empty pred column only if no preds; mel+chart always shown when present.
- Overlay already supports `strip_split` playhead; keep that path.

## Approaches considered

1. **Separate `golden_strip/` + new infer script** (chosen) — preserves square golden.
2. Overwrite `golden/` — breaks old square preds.
3. Dual layouts in one dir — messy manifests/UI.

## Success criteria

- 10 tracks in `golden_strip` with mel + GT chart strips.
- 4 stitched pred PNGs per track for the listed ckpts.
- Player shows 3 stacked images; switching dropdown swaps only the bottom chart; playhead aligns on all three.
- Mask never shown.
