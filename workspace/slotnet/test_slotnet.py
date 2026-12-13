"""CPU unit tests for slotnet (no dataset needed)."""

import numpy as np
import torch

from slotnet.dataset import Item, SongStore, collate, make_window
from slotnet.evaluate import predict_song, song_metrics, topk_mask
from slotnet.net import NetConfig, SlotNet, slotnet_loss

TINY = dict(d_model=32, n_layers=1, n_heads=2, cnn_channels=(8, 8, 8))


def _fake_batch(b=2, s=60, t=300):
    torch.manual_seed(0)
    return {
        "mel": torch.randn(b, t, 80),
        "slot_frame": torch.linspace(5, t - 5, s).long().expand(b, s).clone(),
        "pos": torch.arange(s).remainder(12).expand(b, s).clone(),
        "beat": (torch.arange(s) // 12).remainder(8).expand(b, s).clone(),
        "log_bpm": torch.zeros(b, s),
        "labels": torch.randint(-1, 10, (b, s)),
        "slot_mask": torch.ones(b, s, dtype=torch.bool),
        "course": torch.tensor([1, 3]),
    }


def test_forward_and_loss_backward():
    model = SlotNet(NetConfig(**TINY))
    batch = _fake_batch()
    out = model(batch)
    assert out["presence"].shape == (2, 60) and out["type"].shape == (2, 60, 9)
    losses = slotnet_loss(out, batch["labels"])
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])


def test_gather_reads_the_slot_frame():
    model = SlotNet(NetConfig(**TINY | {"d_model": 8, "pool_radius": 0}))
    feats = torch.arange(10, dtype=torch.float32).view(1, 10, 1).expand(1, 10, 8)
    g = model.gather(feats, torch.tensor([[0, 3, 9]]))
    assert g[0, :, 0].tolist() == [0.0, 3.0, 9.0]


def test_collate_pads_and_masks():
    a = {"mel": torch.zeros(10, 80), "slot_frame": torch.arange(4), "pos": torch.zeros(4, dtype=torch.long),
         "beat": torch.zeros(4, dtype=torch.long), "log_bpm": torch.zeros(4), "labels": torch.ones(4, dtype=torch.long),
         "course": torch.tensor(0), "level": torch.tensor(0), "style": torch.zeros(6), "style_known": torch.tensor(True)}
    b = {k: (v[:2] if k not in ("mel", "course", "level", "style", "style_known") else v) for k, v in a.items()}
    out = collate([a, b])
    assert out["slot_mask"].tolist() == [[True] * 4, [True, True, False, False]]
    assert out["labels"][1, 2:].tolist() == [-1, -1]


def test_metrics_perfect_and_topk():
    labels = np.array([0, 1, 2, -1, 0, 3, 5, 0, 9])
    p_ev = np.array([0.1, 0.9, 0.8, 0.99, 0.2, 0.7, 0.8, 0.1, 0.9])
    p_ty = np.zeros((9, 9))
    for i, c in enumerate(labels):
        if c > 0:
            p_ty[i, c - 1] = 1.0
    m = song_metrics(labels, p_ev, p_ty)
    assert m["f1_k"] == 1.0 and m["f1_05"] == 1.0 and m["type_acc"] == 1.0 and m["color_acc"] == 1.0
    assert not topk_mask(p_ev, labels >= 0, 5)[3]  # ignored tick never picked


def test_tolerant_f1_accepts_one_tick_miss():
    labels = np.array([0, 1, 0, 0, 0, 0])
    m = song_metrics(labels, np.array([0, 0, 0.9, 0, 0, 0.0]), None)
    assert m["f1_k"] == 0.0 and m["f1_k_tol"] == 1.0


def test_predict_song_covers_every_tick(tmp_path):
    key = "song"
    (tmp_path / key).mkdir()
    n, n_frames = 2000, 6000
    np.save(tmp_path / key / "mel.npy", np.random.randn(n_frames, 80).astype(np.float16))
    np.savez(
        tmp_path / key / "grid.npz",
        Hard_frames=np.linspace(0, n_frames - 1, n).astype(np.int32),
        Hard_pos=(np.arange(n) % 12).astype(np.int8),
        Hard_beat=((np.arange(n) // 12) % 4).astype(np.int8),
        Hard_bpm=np.full(n, 150.0, dtype=np.float32),
        Hard_labels=np.random.randint(-1, 10, n).astype(np.int8),
    )
    store = SongStore(tmp_path)
    it = Item(key, 2)
    w = make_window(store, it, 100, 300)
    assert w["slot_frame"].min() >= 0 and w["slot_frame"].max() < w["mel"].shape[0]
    model = SlotNet(NetConfig(**TINY)).eval()
    p_ev, p_ty = predict_song(model, store, it, torch.device("cpu"))
    assert p_ev.shape == (n,) and (p_ev > 0).all() and np.allclose(p_ty.sum(-1), 1.0, atol=1e-4)


def test_masked_model_and_iterative_decode(tmp_path):
    from slotnet.evaluate import decode_song
    from slotnet.net import MASK, mask_labels

    model = SlotNet(NetConfig(**TINY, masked=True, use_level=True))
    batch = _fake_batch()
    batch["level"] = torch.tensor([3, 9])
    batch["label_in"], only = mask_labels(batch["labels"])
    assert (batch["label_in"][batch["labels"] < 0] == MASK).all()
    slotnet_loss(model(batch), batch["labels"], only=only)["loss"].backward()

    key, n, n_frames = "s", 1000, 3000
    (tmp_path / key).mkdir()
    np.save(tmp_path / key / "mel.npy", np.random.randn(n_frames, 80).astype(np.float16))
    np.savez(tmp_path / key / "grid.npz", Oni_frames=np.linspace(0, n_frames - 1, n).astype(np.int32),
             Oni_pos=(np.arange(n) % 12).astype(np.int8), Oni_beat=((np.arange(n) // 12) % 4).astype(np.int8),
             Oni_bpm=np.full(n, 150.0, dtype=np.float32), Oni_labels=np.zeros(n, dtype=np.int8))
    dec, p_ev, p_ty = decode_song(model.eval(), SongStore(tmp_path), Item(key, 3, 8), torch.device("cpu"), window=300, stride=150, n_iter=4)
    assert dec.shape == (n,) and (dec >= 0).all() and (dec <= 9).all()


def test_make_playable_closes_rolls_and_drops_stray_ends():
    from slotnet.generate import balloon_counts, make_playable

    lab = np.array([9, 1, 5, 0, 0, 1, 7, 0, 0, 0, 9, 0, 6], dtype=np.int8)
    out = make_playable(lab, ticks_per_beat=2)
    assert out[0] == 0  # stray END
    assert list(out[2:6]) == [5, 0, 9, 1]  # roll closed before the next hit
    assert out[10] == 9 and balloon_counts(out, ticks_per_beat=2) == [11]  # 2 beats at 120 BPM = 1 s x 10.7 hits/s (Oni)
    assert balloon_counts(out, "Easy", 120.0, ticks_per_beat=2) == [5]
    assert out[12] == 3  # trailing big roll with no room → big hit


def test_make_playable_keeps_a_gap_after_rolls():
    from slotnet.generate import make_playable

    # notes inside a roll the model closes later: dropped, roll kept
    lab = np.zeros(30, dtype=np.int8)
    lab[0], lab[3], lab[5], lab[8], lab[20] = 5, 1, 2, 9, 1
    out = make_playable(lab, ticks_per_beat=4)
    assert out[0] == 5 and out[8] == 9 and out[3] == 0 and out[5] == 0 and out[20] == 1
    # END right before a note: END moves half a beat earlier
    lab = np.zeros(30, dtype=np.int8)
    lab[0], lab[10], lab[11] = 7, 9, 1
    out = make_playable(lab, ticks_per_beat=4)
    assert out[9] == 9 and out[10] == 0 and out[11] == 1
    # no room for a roll before the next note: plain hit
    lab = np.zeros(10, dtype=np.int8)
    lab[0], lab[2] = 6, 1
    out = make_playable(lab, ticks_per_beat=4)
    assert out[0] == 3 and out[2] == 1 and 9 not in out


def test_consolidate_sustains_glues_fragments_and_drops_blips():
    from slotnet.generate import consolidate_sustains
    from tickchart import C
    lab = np.zeros(40, dtype=np.int8)
    lab[0], lab[4], lab[6], lab[10] = C["ROLL"], C["END"], C["ROLL"], C["END"]  # split roll
    lab[20], lab[21] = C["BALLOON"], C["END"]  # blip shorter than half a beat
    lab[30] = C["KA"]
    out = consolidate_sustains(lab, ticks_per_beat=4)
    assert out[0] == C["ROLL"] and out[10] == C["END"] and out[4] == 0 and out[6] == 0
    assert out[20] == C["DON"] and out[21] == 0 and out[30] == C["KA"]


def test_mert_branch_forward_and_no_mel():
    import torch
    from slotnet.net import NetConfig, SlotNet, slotnet_loss
    for use_mel in (True, False):
        cfg = NetConfig(d_model=32, n_layers=1, n_heads=2, mert_layers=2, use_mel=use_mel)
        m = SlotNet(cfg)
        b, s, t = 2, 20, 60
        batch = {
            "mel": torch.randn(b, t, 80), "slot_frame": torch.randint(0, t, (b, s)),
            "pos": torch.randint(0, 12, (b, s)), "beat": torch.randint(0, 4, (b, s)),
            "log_bpm": torch.zeros(b, s), "course": torch.zeros(b, dtype=torch.long),
            "level": torch.zeros(b, dtype=torch.long), "slot_mask": torch.ones(b, s, dtype=torch.bool),
            "mert": torch.randn(b, s, 3, 2, 768).half(),
        }
        out = m(batch)
        loss = slotnet_loss(out, torch.randint(0, 3, (b, s)))["loss"]
        loss.backward()
        assert m.mert_w.grad is not None


def test_chart_style_and_style_conditioning():
    import torch
    from slotnet.dataset import STYLE_DIM, chart_style
    from slotnet.net import NetConfig, SlotNet
    lab = np.zeros(48, dtype=np.int64)
    lab[[0, 12, 24, 36]] = [1, 2, 1, 2]
    lab[6] = 1
    v = chart_style(lab, np.arange(48) % 12)
    assert v.shape == (STYLE_DIM,) and abs(v[1] - 0.4) < 1e-6 and abs(v[2] - 0.2) < 1e-6
    m = SlotNet(NetConfig(d_model=32, n_layers=1, n_heads=2, style_dim=STYLE_DIM))
    b, s, t = 2, 16, 40
    batch = {
        "mel": torch.randn(b, t, 80), "slot_frame": torch.randint(0, t, (b, s)),
        "pos": torch.randint(0, 12, (b, s)), "beat": torch.randint(0, 4, (b, s)),
        "log_bpm": torch.zeros(b, s), "course": torch.zeros(b, dtype=torch.long),
        "level": torch.zeros(b, dtype=torch.long), "slot_mask": torch.ones(b, s, dtype=torch.bool),
        "style": torch.randn(b, STYLE_DIM), "style_known": torch.tensor([True, False]),
    }
    out = m(batch)
    out["presence"].sum().backward()
    assert m.style_unk.grad is not None


def test_drop_adjacent_keeps_the_surer_hit():
    from slotnet.generate import drop_adjacent
    lab = np.array([1, 2, 0, 1, 0, 0, 1, 1], dtype=np.int8)
    p = np.array([0.6, 0.9, 0, 0.8, 0, 0, 0.9, 0.7], dtype=np.float32)
    out = drop_adjacent(lab, p)
    assert out.tolist() == [0, 2, 0, 1, 0, 0, 1, 0]


def test_rebalance_moves_the_closest_hits_and_spans():
    from slotnet.generate import rebalance
    lab = np.array([1, 1, 1, 1, 5, 0, 9, 5, 0, 9], dtype=np.int8)
    pt = np.full((10, 9), 0.01, dtype=np.float32)
    pt[:4, 0] = 0.9
    pt[2, 1] = 0.6  # tick 2: closest to KA
    pt[3, 2] = 0.5  # tick 3: closest to big DON
    pt[7, 6] = 0.4  # second roll: closer to balloon
    out = rebalance(lab, pt, ka_share=0.25, big_share=0.25, balloon_share=0.5)
    assert out.tolist() == [1, 1, 2, 3, 5, 0, 9, 7, 0, 9]


def test_add_sustains_fills_a_free_gap():
    from slotnet.generate import add_sustains
    lab = np.zeros(48, dtype=np.int8)
    lab[[0, 2, 30]] = 1  # tick 2 is followed by 28 free ticks (> 2 beats of 12)
    pt = np.full((48, 9), 0.01, dtype=np.float32)
    pt[2, 4] = 0.6
    out = add_sustains(lab, pt, rate=16 / 4)  # 4 beats → 1 head wanted
    assert out[2] == 5 and out[30 - 6] == 9 and out[0] == 1 and out[30] == 1


def test_repeat_motifs_copies_a_similar_earlier_measure():
    from slotnet.generate import repeat_motifs, repeat_rate
    meas = np.repeat(np.arange(4), 4)
    lab = np.array([1, 0, 1, 0, 2, 0, 0, 0, 1, 0, 1, 1, 2, 0, 1, 0], dtype=np.int8)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(4, 8)), rng.normal(size=(4, 8))
    feat = np.concatenate([a, b, a + 0.01, b + 0.01])  # measures 2 and 0 sound alike
    assert repeat_rate(lab, meas) == 0
    out = repeat_motifs(lab, meas, feat, target=0.5)
    assert out[8:12].tolist() == [1, 0, 1, 0] and repeat_rate(out, meas) > 0


def test_distill_loss_teacher_with_mert_student_without():
    import torch
    from slotnet.net import NetConfig, SlotNet, distill_loss
    b, s, t = 2, 20, 60
    batch = {
        "mel": torch.randn(b, t, 80), "slot_frame": torch.randint(0, t, (b, s)),
        "pos": torch.randint(0, 12, (b, s)), "beat": torch.randint(0, 4, (b, s)),
        "log_bpm": torch.zeros(b, s), "course": torch.zeros(b, dtype=torch.long),
        "level": torch.zeros(b, dtype=torch.long), "slot_mask": torch.ones(b, s, dtype=torch.bool),
        "mert": torch.randn(b, s, 3, 2, 768).half(),
    }
    labels = torch.randint(0, 3, (b, s))
    teacher = SlotNet(NetConfig(d_model=32, n_layers=1, n_heads=2, mert_layers=2)).eval()
    student = SlotNet(NetConfig(d_model=32, n_layers=1, n_heads=2, mert_distill=True)).train()
    with torch.no_grad():
        t_out = teacher({**batch, "want_mert": True})
    out = student(batch)
    kd = distill_loss(out, t_out, labels)
    assert set(kd) == {"kd_presence", "kd_type", "kd_mert"} and all(torch.isfinite(v) for v in kd.values())
    sum(kd.values()).backward()
    assert student.mert_pred.weight.grad is not None
    student.eval()
    assert "mert_pred" not in student(batch)  # inference graph has no MERT anywhere


def test_map_by_frame_moves_events_to_nearest_tick():
    from slotnet.dataset import map_by_frame

    src_f = np.array([0, 10, 20, 30, 40])
    src_l = np.array([1, 0, 2, -1, 3])
    dst_f = np.array([0, 5, 11, 19, 25, 45])
    out = map_by_frame(src_f, src_l, dst_f, tol=2)
    assert out.tolist() == [1, 0, 0, 2, 0, 0]  # frame 40 is 5 frames from 45: dropped


def test_load_init_extends_course_table_and_keeps_new_inputs_zero():
    from slotnet.net import load_init

    old = SlotNet(NetConfig(d_model=32, n_layers=1, n_heads=2, cnn_channels=(4, 4, 4), masked=True, n_courses=4))
    new = SlotNet(NetConfig(d_model=32, n_layers=1, n_heads=2, cnn_channels=(4, 4, 4), masked=True, n_courses=5, ref=True, gogo=True))
    added = load_init(new, old.state_dict())
    assert set(added) == {"ref_emb.weight", "gogo_emb.weight"}
    assert torch.equal(new.course_emb.weight[4], old.course_emb.weight[3])
    assert not new.ref_emb.weight.any()
