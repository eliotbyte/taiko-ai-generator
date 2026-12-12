"""CPU unit tests for slotnet (no dataset needed)."""

import numpy as np
import pytest
import torch

from chart_parser import BpmSegment
from slotnet.data import DON, IGNORE, KA, REST, snap_course, synth_grid
from slotnet.dataset import Item, SongStore, collate, make_window
from slotnet.evaluate import predict_song, song_metrics, topk_mask
from slotnet.net import NetConfig, SlotNet, slotnet_loss


def test_synth_grid_phase_restarts_on_bpm_change():
    segs = [BpmSegment(start_sec=1.0, bpm=120.0), BpmSegment(start_sec=3.0, bpm=60.0)]
    t, sub, beat, bpm = synth_grid(segs, 5.0)
    # 120 BPM: 16th = 0.125 s → 16 slots in [1, 3); 60 BPM: 0.25 s → 8 slots in [3, 5)
    assert len(t) == 24
    assert t[0] == pytest.approx(1.0) and t[16] == pytest.approx(3.0)
    assert list(sub[:5]) == [0, 1, 2, 3, 0]
    assert sub[16] == 0 and beat[16] == 0
    assert bpm[15] == 120 and bpm[16] == 60


def test_snap_course_types_spans_and_lost():
    t, _, _, bpm = synth_grid([BpmSegment(start_sec=0.0, bpm=120.0)], 4.0)  # 0.125 s slots
    events = [
        {"time": 0.0, "type": "DON"},
        {"time": 0.26, "type": "KA_BIG"},  # 10 ms late → slot 2
        {"time": 0.5, "type": "ROLL_START"},
        {"time": 1.0, "type": "ROLL_END"},
        {"time": 1.5 + 0.06, "type": "KA"},  # 60 ms off a 125 ms grid → lost (tol 56 ms)
        {"time": 2.0, "type": "DON"},
        {"time": 2.01, "type": "KA"},  # same slot as previous → lost
    ]
    lab, big, lost = snap_course(events, t, bpm)
    assert lab[0] == DON and lab[2] == KA and big[2] == 1
    assert (lab[4:9] == IGNORE).all()
    assert lab[16] == DON
    assert lab[12] == REST and lab[13] == REST
    assert lost == pytest.approx(2 / 5)


def _fake_batch(b=2, s=40, t=300):
    torch.manual_seed(0)
    labels = torch.randint(-1, 3, (b, s))
    return {
        "mel": torch.randn(b, t, 80),
        "slot_frame": torch.linspace(5, t - 5, s).long().expand(b, s).clone(),
        "subdiv": torch.arange(s).remainder(4).expand(b, s).clone(),
        "beat": (torch.arange(s) // 4).remainder(4).expand(b, s).clone(),
        "log_bpm": torch.zeros(b, s),
        "labels": labels,
        "slot_mask": torch.ones(b, s, dtype=torch.bool),
        "course": torch.tensor([1, 3]),
    }


def test_forward_and_loss_backward():
    model = SlotNet(NetConfig(d_model=64, n_layers=1, n_heads=2, cnn_channels=(8, 8, 8)))
    batch = _fake_batch()
    out = model(batch)
    assert out["presence"].shape == (2, 40) and out["type"].shape == (2, 40, 2)
    losses = slotnet_loss(out, batch["labels"])
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])


def test_gather_reads_the_slot_frame():
    model = SlotNet(NetConfig(d_model=8, n_layers=1, n_heads=2, cnn_channels=(8, 8, 8), pool_radius=0))
    feats = torch.arange(10, dtype=torch.float32).view(1, 10, 1).expand(1, 10, 8)
    g = model.gather(feats, torch.tensor([[0, 3, 9]]))
    assert g[0, :, 0].tolist() == [0.0, 3.0, 9.0]


def test_collate_pads_and_masks():
    a = {"mel": torch.zeros(10, 80), "slot_frame": torch.arange(4), "subdiv": torch.zeros(4, dtype=torch.long),
         "beat": torch.zeros(4, dtype=torch.long), "log_bpm": torch.zeros(4), "labels": torch.ones(4, dtype=torch.long),
         "course": torch.tensor(0)}
    b = {k: (v[:2] if k not in ("mel", "course") else v) for k, v in a.items()}
    out = collate([a, b])
    assert out["slot_mask"].tolist() == [[True] * 4, [True, True, False, False]]
    assert out["labels"][1, 2:].tolist() == [-1, -1]


def test_metrics_perfect_and_topk():
    labels = np.array([0, 1, 2, -1, 0, 1])
    p_hit = np.array([0.1, 0.9, 0.8, 0.99, 0.2, 0.7])
    p_ka = np.array([0, 0.1, 0.9, 0, 0, 0.2])
    m = song_metrics(labels, p_hit, p_ka)
    assert m["f1_k"] == 1.0 and m["f1_05"] == 1.0 and m["type_acc"] == 1.0
    assert not topk_mask(p_hit, labels >= 0, 3)[3]  # ignored slot never picked


def test_predict_song_covers_every_slot(tmp_path):
    key = "song"
    (tmp_path / key).mkdir()
    n_slots, n_frames = 1100, 6000
    np.save(tmp_path / key / "mel.npy", np.random.randn(n_frames, 80).astype(np.float16))
    np.savez(
        tmp_path / key / "grid.npz",
        frames=np.linspace(0, n_frames - 1, n_slots).astype(np.int32),
        subdiv=(np.arange(n_slots) % 4).astype(np.int8),
        beat=((np.arange(n_slots) // 4) % 4).astype(np.int8),
        bpm=np.full(n_slots, 150.0, dtype=np.float32),
        labels=np.random.randint(-1, 3, (4, n_slots)).astype(np.int8),
    )
    store = SongStore(tmp_path)
    w = make_window(store, Item(key, 2), 100, 300)
    assert w["slot_frame"].min() >= 0 and w["slot_frame"].max() < w["mel"].shape[0]
    model = SlotNet(NetConfig(d_model=32, n_layers=1, n_heads=2, cnn_channels=(8, 8, 8))).eval()
    p_hit, p_ka = predict_song(model, store, Item(key, 2), torch.device("cpu"))
    assert p_hit.shape == (n_slots,) and np.isfinite(p_hit).all() and (p_hit > 0).all()
