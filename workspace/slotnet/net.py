"""SlotNet: mel CNN (10 ms frames) → gather at chart ticks → bidirectional Transformer → heads.

Ticks: 12 per quarter beat on the course's own measures (tickchart).
Heads: presence (any event on this tick) and type (9 event classes: DON, KA, DON_BIG, KA_BIG,
ROLL, ROLL_BIG, BALLOON, BALLOON_BIG, END), the type head trained on event ticks only.
No autoregression: the model sees the whole window of audio in both directions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import MAX_BEAT, MAX_LEVEL, N_CLASSES, N_MELS, N_TYPES, TICKS_PER_BEAT


@dataclass
class NetConfig:
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.1
    cnn_channels: tuple[int, int, int] = (16, 32, 64)
    pool_radius: int = 2  # max over ±2 frames (±20 ms) around the slot frame
    n_courses: int = 4
    masked: bool = False  # chart-in input: known/MASK labels per tick (iterative decoding)
    use_level: bool = False  # condition on the course LEVEL (stars, 0 = unknown)
    mert_layers: int = 0  # >0: add frozen MERT features (batch["mert"]: [B, S, K, L, 768])
    mert_k: int = 3  # MERT frames per tick
    use_mel: bool = True  # mel CNN branch
    style_dim: int = 0  # >0: condition on chart style stats (batch["style"], ["style_known"])
    mert_distill: bool = False  # training-only head: predict the teacher's MERT feature at each tick from mel
    ref: bool = False  # condition on the next harder course's chart (batch["ref"], REF_NONE = not given)
    gogo: bool = False  # condition on gogo time per tick (batch["gogo"]: 0 off, 1 on, 2 unknown)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cnn_channels"] = list(self.cnn_channels)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> NetConfig:
        d = dict(d)
        d["cnn_channels"] = tuple(d["cnn_channels"])
        return cls(**d)


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
        )
        self.pool = nn.MaxPool2d((1, 2))  # pool frequency only, keep 10 ms time resolution

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(x))


class _TemporalBlock(nn.Module):
    def __init__(self, d: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, D]
        h = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.drop(F.gelu(h))


class FrameEncoder(nn.Module):
    """[B, T, 80] mel → [B, T, D]; receptive field ≈ ±21 frames (±210 ms)."""

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        chans = (1, *cfg.cnn_channels)
        self.cnn = nn.Sequential(*[_ConvBlock(a, b) for a, b in zip(chans[:-1], chans[1:])])
        freq = N_MELS // (2 ** len(cfg.cnn_channels))
        self.proj = nn.Linear(cfg.cnn_channels[-1] * freq, cfg.d_model)
        self.temporal = nn.Sequential(*[_TemporalBlock(cfg.d_model, d, cfg.dropout) for d in (1, 2, 4, 8)])

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.cnn(mel.unsqueeze(1))  # [B, C, T, F']
        b, c, t, f = x.shape
        x = self.proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))
        return self.temporal(x)


def _sinusoid(n: int, d: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class SlotNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or NetConfig()
        if cfg.use_mel:
            self.frames = FrameEncoder(cfg)
        if cfg.mert_layers:
            self.mert_w = nn.Parameter(torch.zeros(cfg.mert_layers))  # softmax layer mix
            self.mert_norm = nn.LayerNorm(768)
            self.mert_proj = nn.Sequential(
                nn.Dropout(cfg.dropout), nn.Linear(cfg.mert_k * 768, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, cfg.d_model)
            )
        self.pos_emb = nn.Embedding(TICKS_PER_BEAT, cfg.d_model)
        self.beat_emb = nn.Embedding(MAX_BEAT, cfg.d_model)
        self.course_emb = nn.Embedding(cfg.n_courses, cfg.d_model)
        self.bpm_proj = nn.Linear(1, cfg.d_model)
        if cfg.masked:
            self.label_emb = nn.Embedding(N_CLASSES + 1, cfg.d_model)  # N_CLASSES = MASK
        if cfg.use_level:
            self.level_emb = nn.Embedding(MAX_LEVEL + 1, cfg.d_model)
        if cfg.style_dim:
            self.style_proj = nn.Sequential(nn.Linear(cfg.style_dim, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, cfg.d_model))
            self.style_unk = nn.Parameter(torch.zeros(cfg.d_model))
        if cfg.ref:
            self.ref_emb = nn.Embedding(N_CLASSES + 1, cfg.d_model)  # N_CLASSES = not given
            nn.init.zeros_(self.ref_emb.weight)
        if cfg.gogo:
            self.gogo_emb = nn.Embedding(3, cfg.d_model)
            nn.init.zeros_(self.gogo_emb.weight)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, cfg.d_model * 4, cfg.dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.context = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        if cfg.mert_distill:
            self.mert_pred = nn.Linear(cfg.d_model, 768)
        self.presence_head = nn.Linear(cfg.d_model, 1)
        self.type_head = nn.Linear(cfg.d_model, N_TYPES)  # class - 1

    def gather(self, feats: torch.Tensor, slot_frame: torch.Tensor) -> torch.Tensor:
        """Max-pool frame features over ±pool_radius around each slot frame. [B, S, D]"""
        t = feats.shape[1]
        r = self.cfg.pool_radius
        offs = torch.arange(-r, r + 1, device=feats.device)
        idx = (slot_frame.unsqueeze(-1) + offs).clamp(0, t - 1)  # [B, S, K]
        b, s, k = idx.shape
        g = torch.gather(feats, 1, idx.reshape(b, s * k, 1).expand(-1, -1, feats.shape[2]))
        return g.reshape(b, s, k, -1).amax(dim=2)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = torch.zeros(*batch["pos"].shape, self.cfg.d_model, device=batch["pos"].device)
        extra = {}
        if self.cfg.use_mel:
            g = self.gather(self.frames(batch["mel"]), batch["slot_frame"])
            x = x + g
            if self.cfg.mert_distill and self.training:
                extra["mert_pred"] = self.mert_pred(g)
        if self.cfg.mert_layers:
            m = self.mert_mix(batch["mert"])
            if self.training or batch.get("want_mert"):
                extra["mert_mix"] = m[:, :, self.cfg.mert_k // 2]
            x = x + self.mert_proj(m.flatten(2))
        x = (
            x
            + self.pos_emb(batch["pos"])
            + self.beat_emb(batch["beat"])
            + self.bpm_proj(batch["log_bpm"].unsqueeze(-1))
            + self.course_emb(batch["course"]).unsqueeze(1)
            + _sinusoid(x.shape[1], x.shape[2], x.device)
        )
        if self.cfg.masked:
            x = x + self.label_emb(batch["label_in"])
        if self.cfg.use_level:
            x = x + self.level_emb(batch["level"]).unsqueeze(1)
        if self.cfg.ref:
            x = x + self.ref_emb(batch["ref"])
        if self.cfg.gogo:
            x = x + self.gogo_emb(batch["gogo"])
        if self.cfg.style_dim:
            st = self.style_proj(batch["style"].float())
            st = torch.where(batch["style_known"].view(-1, 1), st, self.style_unk.expand_as(st))
            x = x + st.unsqueeze(1)
        x = self.context(x, src_key_padding_mask=~batch["slot_mask"])
        x = self.norm(x)
        return {"presence": self.presence_head(x).squeeze(-1), "type": self.type_head(x), **extra}

    def mert_mix(self, mert: torch.Tensor) -> torch.Tensor:
        """[B, S, K, L, 768] cached MERT layers → layer mix, LayerNorm → [B, S, K, 768]."""
        m = (mert.float() * torch.softmax(self.mert_w, 0)[:, None]).sum(3)
        return self.mert_norm(m)


MASK = N_CLASSES


def load_init(model: "SlotNet", state: dict) -> list[str]:
    """Start a model from another checkpoint's weights: new inputs keep their (zero) init, a
    course table with fewer rows is copied and the extra courses start from the last one (Oni)."""
    own = model.state_dict()
    for k, v in state.items():
        if k not in own:
            continue
        if own[k].shape == v.shape:
            own[k] = v
        elif k == "course_emb.weight" and v.shape[1] == own[k].shape[1]:
            own[k][: len(v)] = v
            own[k][len(v):] = v[-1]
    model.load_state_dict(own)
    return [k for k in own if k not in state]


def distill_loss(out: dict[str, torch.Tensor], teacher: dict[str, torch.Tensor], labels: torch.Tensor,
                 only: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Soft targets from a teacher on the same ticks as slotnet_loss: presence BCE against the
    teacher's probability, type KL(teacher || student) on GT event ticks, and (if the student has
    the head) 1 - cosine between the student's mel-based guess and the teacher's MERT feature."""
    valid = labels >= 0
    if only is not None:
        valid = valid & only
    hit = valid & (labels > 0)
    if not valid.any():
        zero = out["presence"].sum() * 0.0
        return {"kd_presence": zero, "kd_type": zero} | ({"kd_mert": zero} if "mert_pred" in out and "mert_mix" in teacher else {})
    pres = F.binary_cross_entropy_with_logits(out["presence"][valid].float(), torch.sigmoid(teacher["presence"][valid].float()))
    if hit.any():
        typ = F.kl_div(F.log_softmax(out["type"][hit].float(), -1), F.log_softmax(teacher["type"][hit].float(), -1),
                       log_target=True, reduction="batchmean")
    else:
        typ = out["type"].sum() * 0.0
    res = {"kd_presence": pres, "kd_type": typ}
    if "mert_pred" in out and "mert_mix" in teacher:
        m = labels >= 0
        res["kd_mert"] = 1 - F.cosine_similarity(out["mert_pred"][m].float(), teacher["mert_mix"][m].float(), dim=-1).mean()
    return res


def mask_labels(labels: torch.Tensor, gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """MaskGIT-style corruption: per sample a mask rate r = cos(u·π/2), u ~ U(0,1); masked ticks
    (and ignored ones) become MASK. Returns (label_in, masked)."""
    b, s = labels.shape
    u = torch.rand(b, 1, device=labels.device, generator=gen)
    r = torch.cos(u * math.pi / 2)
    masked = torch.rand(b, s, device=labels.device, generator=gen) < r
    label_in = torch.where(masked | (labels < 0), torch.full_like(labels, MASK), labels)
    return label_in, masked


def slotnet_loss(out: dict[str, torch.Tensor], labels: torch.Tensor, type_weight: float = 1.0, only: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """labels: -1 ignore, 0 rest, 1..9 event classes (tickchart.CLASSES). only: loss on these ticks."""
    if only is not None:
        labels = torch.where(only, labels, torch.full_like(labels, -1))
    valid = labels >= 0
    hit = labels > 0
    pres = F.binary_cross_entropy_with_logits(out["presence"][valid].float(), hit[valid].float())
    if hit.any():
        typ = F.cross_entropy(out["type"][hit].float(), labels[hit] - 1)
    else:
        typ = out["type"].sum() * 0.0
    return {"loss": pres + type_weight * typ, "presence": pres, "type": typ}
