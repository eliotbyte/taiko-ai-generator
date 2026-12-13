#!/usr/bin/env python3
"""Export a mel-only SlotNet checkpoint for the browser (onnxruntime-web) and check it against PyTorch.

    python workspace/slotnet/export_onnx.py --ckpt workspace/train/outputs/slotnet/kd-v1/best.pt --out player/public/model

The model is split in two graphs so the browser runs the expensive mel CNN once per song:
  encoder.onnx   mel [1, T, 80] -> frame features [1, T, D]   (receptive field +-21 frames, so a
                 song can be encoded in overlapping chunks and stitched exactly)
  context.onnx   per tick: frame features max-pooled at the tick (+-2 frames, done in JS), tick
                 grid, course/level/style, label_in (MaskGIT), ref (next harder course's chart),
                 gogo -> presence logit, type probabilities
  meta.onnx      (--meta) song metadata from beat-pooled frame features: gogo per beat, demo
                 start, genre, star level per course, Ura (slotnet/meta.py)
  *.int8.onnx    dynamic int8 quantization of the MatMul weights (4x smaller, for WASM)
  mel_fb.bin     librosa mel filterbank, float32 [80, 513]
  model.json     constants, style table (course:level -> style vector), post-processing targets,
                 parity report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import CACHE_DIR, COURSES, FPS, HOP, MAX_BEAT, MAX_LEVEL, N_FFT, N_MELS, SR, TICKS_PER_BEAT  # noqa: E402
from slotnet.dataset import CTX_FRAMES, GOGO_UNK, REF_NONE, STYLE_NAMES, SongStore, items_for, load_index, make_window, select  # noqa: E402
from slotnet.generate import target_table  # noqa: E402
from slotnet.net import MASK, NetConfig, SlotNet, _sinusoid  # noqa: E402
from slotnet.meta import GENRES, LEVEL_COURSES  # noqa: E402
from tickchart import CLASSES  # noqa: E402

CTX_INPUTS = ("g", "pos", "beat", "log_bpm", "course", "level", "style", "style_known", "label_in", "ref", "gogo")
CHUNK = 500  # encoder chunk in frames, as in the browser


class Encoder(torch.nn.Module):
    def __init__(self, m: SlotNet) -> None:
        super().__init__()
        self.frames = m.frames

    def forward(self, mel):
        return self.frames(mel)


class Context(torch.nn.Module):
    """SlotNet.forward after the mel gather (masked, level-, style-, ref- and gogo-conditioned model)."""

    def __init__(self, m: SlotNet) -> None:
        super().__init__()
        self.m = m

    def forward(self, g, pos, beat, log_bpm, course, level, style, style_known, label_in, ref, gogo):
        m = self.m
        x = (
            g
            + m.pos_emb(pos)
            + m.beat_emb(beat)
            + m.bpm_proj(log_bpm.unsqueeze(-1))
            + m.course_emb(course).unsqueeze(1)
            + _sinusoid(g.shape[1], g.shape[2], g.device)
            + m.label_emb(label_in)
            + m.level_emb(level).unsqueeze(1)
        )
        st = m.style_proj(style)
        st = torch.where(style_known.view(-1, 1), st, m.style_unk.expand_as(st))
        x = x + st.unsqueeze(1) + m.ref_emb(ref) + m.gogo_emb(gogo)
        x = m.norm(m.context(x))
        return m.presence_head(x).squeeze(-1), torch.softmax(m.type_head(x), -1)


def gather_np(feats: np.ndarray, slot_frame: np.ndarray, r: int) -> np.ndarray:
    idx = np.clip(slot_frame[:, None] + np.arange(-r, r + 1)[None], 0, feats.shape[0] - 1)
    return feats[idx].max(1)


def encode_chunked(sess, mel: np.ndarray, d: int) -> np.ndarray:
    t = mel.shape[1]
    feats = np.zeros((t, d), np.float32)
    for a in range(0, t, CHUNK):
        b = min(t, a + CHUNK)
        lo, hi = max(0, a - CTX_FRAMES), min(t, b + CTX_FRAMES)
        f = sess.run(None, {"mel": mel[:, lo:hi]})[0][0]
        feats[a:b] = f[a - lo : b - lo]
    return feats


def export_meta(ckpt: Path, out: Path) -> dict:
    """meta.onnx: beat tokens -> gogo logit per beat, demo logit per beat, genre / level / Ura."""
    import onnxruntime as ort

    from slotnet.meta import FEAT_DIR, MetaNet

    ck = torch.load(ckpt, map_location="cpu")
    net = MetaNet(ck["d_in"], ck["d_model"], ck["layers"]).eval()
    net.load_state_dict(ck["model"])

    class Wrap(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = net

        def forward(self, x, beat, log_bpm, mask):
            o = self.net(x, beat, log_bpm, mask)
            return o["gogo"], o["demo"], torch.softmax(o["genre"], -1), torch.softmax(o["level"], -1), torch.sigmoid(o["ura"])

    w = Wrap().eval()
    nb = torch.export.Dim("beats", min=8, max=2048)
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(1, 200, ck["d_in"], generator=g), torch.randint(0, 4, (1, 200), generator=g),
         torch.zeros(1, 200), torch.ones(1, 200, dtype=torch.bool))
    p = out / "meta.onnx"
    prog = torch.onnx.export(w, x, input_names=["x", "beat", "log_bpm", "mask"], output_names=["gogo", "demo", "genre", "level", "ura"],
                             dynamic_shapes=({1: nb}, {1: nb}, {1: nb}, {1: nb}), opset_version=18, dynamo=True, external_data=False)
    prog.save(str(p), external_data=False)
    # parity on a real song
    key = json.loads((FEAT_DIR / "index.json").read_text(encoding="utf-8"))["rows"][0]["key"]
    with np.load(FEAT_DIR / f"{key}.npz") as z:
        xx = z["x"].astype(np.float32)[None]
        bb = np.minimum(z["beat"], MAX_BEAT - 1).astype(np.int64)[None]
        lb = np.log(np.clip(z["bpm"], 1, None) / 120.0).astype(np.float32)[None]
    mk = np.ones(bb.shape, dtype=bool)
    with torch.no_grad():
        ref = [t.numpy() for t in w(torch.from_numpy(xx), torch.from_numpy(bb), torch.from_numpy(lb), torch.from_numpy(mk))]
    got = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"x": xx, "beat": bb, "log_bpm": lb, "mask": mk})
    return {"mb": round(p.stat().st_size / 2**20, 1), "max_abs": float(max(np.abs(a - b).max() for a, b in zip(ref, got))), "step": ck["step"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meta", type=Path, default=None, help="slotnet/meta.py checkpoint to export as meta.onnx")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = NetConfig.from_dict(ck["net"])
    assert cfg.use_mel and not cfg.mert_layers and cfg.masked and cfg.use_level and cfg.style_dim and cfg.ref and cfg.gogo, \
        "needs a mel-only masked level+style+ref+gogo model"
    model = SlotNet(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    torch.backends.mha.set_fastpath_enabled(False)  # fused kernels don't export
    enc, ctx = Encoder(model).eval(), Context(model).eval()
    D = cfg.d_model

    g = torch.Generator().manual_seed(0)
    s = 300
    ctx_x = (
        torch.randn(1, s, D, generator=g),
        (torch.arange(s) % TICKS_PER_BEAT).unsqueeze(0),
        ((torch.arange(s) // TICKS_PER_BEAT) % 4).unsqueeze(0),
        torch.full((1, s), float(np.log(150 / 120))),
        torch.tensor([3]),
        torch.tensor([9]),
        torch.zeros(1, len(STYLE_NAMES)),
        torch.tensor([True]),
        torch.full((1, s), MASK),
        torch.randint(0, REF_NONE + 1, (1, s), generator=g),
        torch.randint(0, GOGO_UNK + 1, (1, s), generator=g),
    )
    frames = torch.export.Dim("frames", min=16, max=40000)
    ticks = torch.export.Dim("ticks", min=2, max=4096)
    paths = {}
    for name, mod, x, dyn, ins, outs in (
        ("encoder", enc, (torch.randn(1, 600, N_MELS, generator=g),), ({1: frames},), ["mel"], ["feats"]),
        ("context", ctx, ctx_x, ({1: ticks}, {1: ticks}, {1: ticks}, {1: ticks}, None, None, None, None, {1: ticks}, {1: ticks}, {1: ticks}),
         list(CTX_INPUTS), ["presence", "p_type"]),
    ):
        p = args.out / f"{name}.onnx"
        prog = torch.onnx.export(mod, x, input_names=ins, output_names=outs, dynamic_shapes=dyn, opset_version=18,
                                 dynamo=True, external_data=False)
        prog.save(str(p), external_data=False)
        paths[name] = p

    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name in ("encoder", "context"):
        q = args.out / f"{name}.int8.onnx"
        quantize_dynamic(str(paths[name]), str(q), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
        paths[name + ".int8"] = q

    # parity on a real holdout window: full PyTorch model vs chunked encoder -> numpy gather -> context
    store = SongStore(CACHE_DIR)
    store.style_mode, store.style_table = "default", ck.get("style_table", {})
    item = next(it for it in items_for(select(load_index(CACHE_DIR), "holdout")) if it.name == "Hard")  # has a ref
    n = 640
    w = make_window(store, item, 0, n)
    batch = {k: v.unsqueeze(0) for k, v in w.items()}
    batch["course"], batch["level"] = w["course"].view(1), w["level"].view(1)
    batch["slot_mask"] = torch.ones(1, n, dtype=torch.bool)
    batch["label_in"] = torch.full((1, n), MASK)
    with torch.no_grad():
        ref = model(batch)
    ref_e = torch.sigmoid(ref["presence"][0]).numpy()
    ref_t = torch.softmax(ref["type"][0], -1).numpy()
    mel = w["mel"].numpy()[None]
    report = {}
    for tag in ("", ".int8"):
        es = ort.InferenceSession(str(paths["encoder" + tag]), providers=["CPUExecutionProvider"])
        cs = ort.InferenceSession(str(paths["context" + tag]), providers=["CPUExecutionProvider"])
        gg = gather_np(encode_chunked(es, mel, D), w["slot_frame"].numpy(), cfg.pool_radius)[None]
        feeds = {
            "g": gg, "pos": w["pos"].numpy()[None], "beat": w["beat"].numpy()[None], "log_bpm": w["log_bpm"].numpy()[None],
            "course": w["course"].view(1).numpy(), "level": w["level"].view(1).numpy(),
            "style": w["style"].numpy()[None].astype(np.float32), "style_known": w["style_known"].view(1).numpy(),
            "label_in": np.full((1, n), MASK, np.int64),
            "ref": w["ref"].numpy()[None], "gogo": w["gogo"].numpy()[None],
        }
        pr, pt = cs.run(None, feeds)
        e = 1 / (1 + np.exp(-pr[0]))
        report["int8" if tag else "fp32"] = {
            "mb": round((paths["encoder" + tag].stat().st_size + paths["context" + tag].stat().st_size) / 2**20, 1),
            "max_abs_p_event": float(np.abs(e - ref_e).max()),
            "max_abs_p_type": float(np.abs(pt[0] - ref_t).max()),
            "event_agree@0.5": float(((e > 0.5) == (ref_e > 0.5)).mean()),
        }
    if args.meta:
        report["meta"] = export_meta(args.meta, args.out)
    print(json.dumps(report, indent=1))

    import librosa

    fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS).astype(np.float32)
    (args.out / "mel_fb.bin").write_bytes(fb.tobytes())
    train_items = items_for(select(load_index(CACHE_DIR), "train"))
    levels = {}
    for c in COURSES:
        lv = [it.level for it in train_items if it.name == c and it.level > 0]
        levels[c] = {"default": int(np.median(lv)), "min": int(np.percentile(lv, 2)), "max": int(np.percentile(lv, 98))}
    (args.out / "model.json").write_text(
        json.dumps(
            {
                "sr": SR, "hop": HOP, "n_fft": N_FFT, "n_mels": N_MELS, "fps": FPS,
                "ticks_per_beat": TICKS_PER_BEAT, "max_beat": MAX_BEAT, "max_level": MAX_LEVEL,
                "ctx_frames": CTX_FRAMES, "chunk": CHUNK, "window": 768, "stride": 384, "d_model": D,
                "pool_radius": cfg.pool_radius, "mask": MASK,
                "courses": list(COURSES), "classes": list(CLASSES), "levels": levels,
                "style_names": list(STYLE_NAMES), "style_table": ck.get("style_table", {}),
                "targets": target_table(store),
                "genres": list(GENRES), "meta_courses": list(LEVEL_COURSES), "ref_none": REF_NONE, "gogo_unk": GOGO_UNK,
                "meta_ckpt": str(args.meta).replace("\\", "/") if args.meta else None,
                "ckpt": str(args.ckpt).replace("\\", "/"), "ckpt_step": ck.get("step"),
                "parity": report,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
