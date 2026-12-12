#!/usr/bin/env python3
"""Export a SlotNet checkpoint for the browser (onnxruntime-web) and check it against PyTorch.

    python workspace/slotnet/export_onnx.py --ckpt workspace/train/outputs/slotnet/tick-v1/best.pt --out web/public/model

Writes:
  slotnet.onnx        fp32
  slotnet.int8.onnx   dynamic int8 quantization of the Linear/MatMul weights (smaller download)
  mel_fb.bin          librosa mel filterbank, float32 [80, 513], so the JS front end matches training
  model.json          constants the JS pipeline needs (sr, hop, n_fft, ticks per beat, courses, classes)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slotnet.data import COURSES, FPS, HOP, MAX_BEAT, N_FFT, N_MELS, SR, TICKS_PER_BEAT  # noqa: E402
from slotnet.dataset import CTX_FRAMES  # noqa: E402
from slotnet.net import NetConfig, SlotNet  # noqa: E402
from tickchart import CLASSES  # noqa: E402

INPUTS = ("mel", "slot_frame", "pos", "beat", "log_bpm", "course", "slot_mask")


class _Wrap(torch.nn.Module):
    def __init__(self, m: SlotNet) -> None:
        super().__init__()
        self.m = m

    def forward(self, mel, slot_frame, pos, beat, log_bpm, course, slot_mask):
        out = self.m({"mel": mel, "slot_frame": slot_frame, "pos": pos, "beat": beat, "log_bpm": log_bpm, "course": course, "slot_mask": slot_mask})
        return torch.sigmoid(out["presence"]), torch.softmax(out["type"], -1)


def dummy(t: int = 900, s: int = 300) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "mel": torch.randn(1, t, N_MELS, generator=g),
        "slot_frame": torch.linspace(10, t - 10, s).long().unsqueeze(0),
        "pos": (torch.arange(s) % TICKS_PER_BEAT).unsqueeze(0),
        "beat": ((torch.arange(s) // TICKS_PER_BEAT) % 4).unsqueeze(0),
        "log_bpm": torch.full((1, s), float(np.log(150 / 120))),
        "course": torch.tensor([1]),
        "slot_mask": torch.ones(1, s, dtype=torch.bool),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu")
    model = SlotNet(NetConfig.from_dict(ck["net"]))
    model.load_state_dict(ck["model"])
    model.eval()
    wrap = _Wrap(model).eval()
    torch.backends.mha.set_fastpath_enabled(False)  # fused kernels don't export

    x = dummy()
    onnx_path = args.out / "slotnet.onnx"
    # dynamo exporter: the legacy tracer bakes the trace's sequence length into attention reshapes
    ticks, frames = torch.export.Dim("ticks", min=2, max=4096), torch.export.Dim("frames", min=8, max=20000)
    prog = torch.onnx.export(
        wrap,
        tuple(x[k] for k in INPUTS),
        input_names=list(INPUTS),
        output_names=["p_event", "p_type"],
        dynamic_shapes=({1: frames}, {1: ticks}, {1: ticks}, {1: ticks}, {1: ticks}, None, {1: ticks}),
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    prog.save(str(onnx_path), external_data=False)

    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    q_path = args.out / "slotnet.int8.onnx"
    quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])

    # parity on a different shape than the export trace
    x2 = dummy(t=1700, s=640)
    with torch.no_grad():
        ref_e, ref_t = wrap(*(x2[k] for k in INPUTS))
    feeds = {k: x2[k].numpy() for k in INPUTS}
    report = {}
    for name, path in (("fp32", onnx_path), ("int8", q_path)):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        e, t = sess.run(None, feeds)
        report[name] = {
            "size_mb": round(path.stat().st_size / 2**20, 2),
            "max_abs_p_event": float(np.abs(e - ref_e.numpy()).max()),
            "max_abs_p_type": float(np.abs(t - ref_t.numpy()).max()),
            "event_agree@0.5": float(((e > 0.5) == (ref_e.numpy() > 0.5)).mean()),
        }

    import librosa

    fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS).astype(np.float32)
    (args.out / "mel_fb.bin").write_bytes(fb.tobytes())
    (args.out / "model.json").write_text(
        json.dumps(
            {
                "sr": SR,
                "hop": HOP,
                "n_fft": N_FFT,
                "n_mels": N_MELS,
                "fps": FPS,
                "ticks_per_beat": TICKS_PER_BEAT,
                "max_beat": MAX_BEAT,
                "ctx_frames": CTX_FRAMES,
                "window_ticks": 768,
                "courses": list(COURSES),
                "classes": list(CLASSES),
                "ckpt": str(args.ckpt).replace("\\", "/"),
                "ckpt_step": ck.get("step"),
                "parity": report,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
