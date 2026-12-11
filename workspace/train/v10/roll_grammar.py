"""Grid roll/balloon grammar: illegal bigrams + post-argmax repair."""

from __future__ import annotations

import numpy as np
import torch

from train.constants import NOTE_TO_IDX

REST = NOTE_TO_IDX["REST"]
ROLL_START = NOTE_TO_IDX["ROLL_START"]
ROLL_BIG = NOTE_TO_IDX["ROLL_BIG_START"]
ROLL_END = NOTE_TO_IDX["ROLL_END"]
BALLOON = NOTE_TO_IDX["BALLOON_START"]
BALLOON_BIG = NOTE_TO_IDX["BALLOON_BIG_START"]

HIT = frozenset(
    {
        NOTE_TO_IDX["DON"],
        NOTE_TO_IDX["KA"],
        NOTE_TO_IDX["DON_BIG"],
        NOTE_TO_IDX["KA_BIG"],
        NOTE_TO_IDX["DON_2P"],
        NOTE_TO_IDX["KA_2P"],
    }
)
ROLL_STARTS = frozenset({ROLL_START, ROLL_BIG})
BALLOON_STARTS = frozenset({BALLOON, BALLOON_BIG})
SUSTAIN_ACTIVE = ROLL_STARTS | BALLOON_STARTS


def _v04_hit() -> frozenset[int]:
    from train.v04_labels import V04_TO_IDX

    return frozenset(
        {
            V04_TO_IDX["DON"],
            V04_TO_IDX["KA"],
            V04_TO_IDX["DON_BIG"],
            V04_TO_IDX["KA_BIG"],
        }
    )


def _v04_roll_starts() -> frozenset[int]:
    from train.v04_labels import V04_TO_IDX

    return frozenset({V04_TO_IDX["ROLL_START"], V04_TO_IDX["ROLL_BIG"]})


def illegal_next_mask(prev: int, *, class_set: str, n_classes: int) -> torch.Tensor:
    """Bool mask [C]: True = illegal given previous class (full or v04 idx)."""
    mask = torch.zeros(n_classes, dtype=torch.bool)
    if class_set == "v01":
        return mask
    if class_set == "v04":
        from train.v04_labels import V04_TO_IDX

        starts = _v04_roll_starts()
        end = V04_TO_IDX["ROLL_END"]
        balloon = V04_TO_IDX["BALLOON_START"]
        sustain = starts | {balloon}
        if prev in sustain:
            for c in range(n_classes):
                mask[c] = not (c == prev or c == end)
        elif prev == end:
            mask[end] = True
        return mask

    if prev in SUSTAIN_ACTIVE:
        for c in range(n_classes):
            mask[c] = not (c == prev or c == ROLL_END)
    elif prev == ROLL_END:
        mask[ROLL_END] = True
    return mask


def illegal_transition_matrix(class_set: str, n_classes: int) -> torch.Tensor:
    """[C, C] float: 1 where (prev→next) is illegal."""
    m = torch.zeros(n_classes, n_classes)
    for prev in range(n_classes):
        ill = illegal_next_mask(prev, class_set=class_set, n_classes=n_classes)
        m[prev] = ill.float()
    return m


def bigram_illegal_mass(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    class_set: str,
    illegal_mat: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean softmax mass on illegal next-classes given GT previous label."""
    if class_set == "v01":
        return logits.new_zeros(())
    _bsz, n_slots, n_classes = logits.shape
    if n_slots < 2:
        return logits.new_zeros(())
    if illegal_mat is None:
        illegal_mat = illegal_transition_matrix(class_set, n_classes).to(
            device=logits.device, dtype=logits.dtype
        )
    else:
        illegal_mat = illegal_mat.to(device=logits.device, dtype=logits.dtype)
    probs = torch.softmax(logits[:, 1:, :], dim=-1)
    prev = labels[:, :-1].clamp(0, n_classes - 1)
    rows = illegal_mat[prev]
    return (probs * rows).sum(dim=-1).mean()


# Hard cap: official Easy/Normal rolls are ~1s / ≤16 slots @16th.
# Without this, buggy absorb-into-sustain repair made 20–30s mega-rolls.
MAX_ROLL_SLOTS = 20


def _same_sustain_family(a: int, b: int) -> bool:
    if a in ROLL_STARTS and b in ROLL_STARTS:
        return True
    if a in BALLOON_STARTS and b in BALLOON_STARTS:
        return True
    return False


def merge_adjacent_sustains(pred: np.ndarray | list[int]) -> np.ndarray:
    """Merge END(|REST*)|START with tiny gap into one sustain.

    Forbids back-to-back rolls/balloons (incl. 1–2 REST between from MAX-cap chops).
    """
    out = np.asarray(pred, dtype=np.int64).copy().reshape(-1)
    n = len(out)
    if n < 3:
        return out
    max_gap = 2  # slots of REST allowed between END and next START
    changed = True
    while changed:
        changed = False
        i = 0
        while i < n - 1:
            if int(out[i]) != ROLL_END:
                i += 1
                continue
            # skip REST gap
            j = i + 1
            gap = 0
            while j < n and int(out[j]) == REST and gap < max_gap:
                j += 1
                gap += 1
            if j >= n or int(out[j]) not in SUSTAIN_ACTIVE:
                i += 1
                continue
            k = i - 1
            while k >= 0 and int(out[k]) == ROLL_END:
                k -= 1
            if k < 0 or int(out[k]) not in SUSTAIN_ACTIVE:
                i += 1
                continue
            prev_kind = int(out[k])
            next_kind = int(out[j])
            if not _same_sustain_family(prev_kind, next_kind):
                i += 1
                continue
            # merged length check — don't create endless blobs
            # find end of next run
            t = j
            while t < n and int(out[t]) in SUSTAIN_ACTIVE and _same_sustain_family(
                prev_kind, int(out[t])
            ):
                t += 1
            if t < n and int(out[t]) == ROLL_END:
                t += 1
            merged_len = t - k
            if merged_len > MAX_ROLL_SLOTS + max_gap:
                i += 1
                continue
            out[i:j] = prev_kind  # END + REST → body
            for u in range(j, t):
                if int(out[u]) != ROLL_END:
                    out[u] = prev_kind
            changed = True
            i = t
    return repair_roll_spans_basic(out)


def repair_roll_spans_basic(pred: np.ndarray | list[int]) -> np.ndarray:
    """Core repair without adjacent-merge (used inside merge to re-normalize)."""
    seq = np.asarray(pred, dtype=np.int64).copy().reshape(-1)
    n = len(seq)
    if n == 0:
        return seq

    out = seq.copy()
    active: int | None = None
    run_start = -1
    suppress: int | None = None  # after MAX truncate, eat same-family until HIT

    def close_open(end_i: int) -> None:
        nonlocal active, run_start
        if active is None:
            return
        length = end_i - run_start
        if length <= 1:
            out[run_start] = REST
        else:
            out[end_i - 1] = ROLL_END
            out[run_start : end_i - 1] = active
        active = None
        run_start = -1

    for i in range(n):
        lab = int(out[i])
        if suppress is not None:
            if lab == suppress or (
                lab in SUSTAIN_ACTIVE and _same_sustain_family(suppress, lab)
            ):
                out[i] = REST
                continue
            if lab != REST:
                suppress = None
            # REST keeps suppress (still in the chop gap)

        if active is not None:
            if lab == active:
                if (i - run_start + 1) > MAX_ROLL_SLOTS:
                    kind = active
                    close_open(i)
                    out[i] = REST
                    suppress = kind
                    continue
                continue
            if lab == ROLL_END:
                if i - run_start <= 0:
                    out[i] = REST
                active = None
                run_start = -1
                continue
            close_open(i)
            # fall through

        if lab in SUSTAIN_ACTIVE:
            if suppress is not None and _same_sustain_family(suppress, lab):
                out[i] = REST
                continue
            active = lab
            run_start = i
            continue
        if lab == ROLL_END:
            out[i] = REST
            continue

    if active is not None:
        close_open(n)
    return out


def repair_roll_spans(pred: np.ndarray | list[int]) -> np.ndarray:
    """Post-argmax repair: grammar fix + forbid back-to-back roll/balloon spans."""
    return merge_adjacent_sustains(repair_roll_spans_basic(pred))


def fill_long_rest_gaps(
    gated: np.ndarray,
    ungated: np.ndarray,
    times: np.ndarray | Sequence[float],
    *,
    gap_s: float = 0.75,
) -> np.ndarray:
    """In REST runs longer than gap_s, take ungated (argmax) notes.

    Presence gate digs multi-second holes; ungated usually still has hits there.
    """
    out = np.asarray(gated, dtype=np.int64).copy()
    ung = np.asarray(ungated, dtype=np.int64)
    t = np.asarray(list(times)[: len(out)], dtype=np.float64)
    n = len(out)
    if n == 0 or len(ung) != n or len(t) != n:
        return out
    dt = float(np.median(np.diff(t))) if n > 1 else 0.1
    i = 0
    while i < n:
        if int(out[i]) != REST:
            i += 1
            continue
        j = i + 1
        while j < n and int(out[j]) == REST:
            j += 1
        dur = float(t[j - 1] - t[i]) + dt
        if dur >= gap_s:
            out[i:j] = ung[i:j]
        i = j
    return out


def decode_slot_predictions(
    note_logits: torch.Tensor,
    presence_logits: torch.Tensor | None,
    *,
    class_set: str,
    presence_threshold: float = 0.20,
    repair: bool = True,
    fill_gaps: bool = True,
    times: np.ndarray | Sequence[float] | None = None,
    gap_s: float = 0.75,
    return_ungated: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Argmax (+ optional presence gate) → full-class indices [B, S].

    If return_ungated: (gated_or_filled, pure_argmax). Song-level fill should
    use both after stitch.
    """
    from train.v01_labels import V01_TO_FULL
    from train.v04_labels import V04_TO_FULL

    pred = note_logits.argmax(dim=-1)
    if presence_logits is not None:
        hit = presence_logits.sigmoid() >= presence_threshold
        gated_t = torch.where(hit, pred, torch.zeros_like(pred))
    else:
        gated_t = pred
    gated = gated_t.detach().cpu().numpy().astype(np.int64)
    ungated = pred.detach().cpu().numpy().astype(np.int64)
    if class_set == "v01":
        gated = V01_TO_FULL[gated]
        ungated = V01_TO_FULL[ungated]
    elif class_set == "v04":
        gated = V04_TO_FULL[gated]
        ungated = V04_TO_FULL[ungated]

    if return_ungated:
        # caller stitches then fill_long_rest_gaps song-level
        return gated, ungated

    def _post(g: np.ndarray, u: np.ndarray, t: np.ndarray | None) -> np.ndarray:
        if fill_gaps and t is not None and presence_logits is not None:
            g = fill_long_rest_gaps(g, u, t, gap_s=gap_s)
        if repair and class_set != "v01":
            g = repair_roll_spans(g)
        return g

    if gated.ndim == 1:
        t1 = None if times is None else np.asarray(times, dtype=np.float64)
        return _post(gated, ungated, t1)
    out = np.empty_like(gated)
    for b in range(gated.shape[0]):
        tb = None
        if times is not None:
            times_arr = np.asarray(times)
            tb = times_arr[b] if times_arr.ndim == 2 else times_arr
        out[b] = _post(gated[b], ungated[b], tb)
    return out


def stitch_decode_with_gap_fill(
    chunk_gated: list[list[int]],
    chunk_ungated: list[list[int]],
    chunk_times: list[list[float]],
    *,
    overlap_slots: int = 0,
    gap_s: float = 0.75,
    repair: bool = True,
) -> tuple[list[float], list[int]]:
    """Stitch chunks then fill REST holes >= gap_s from ungated argmax.

    overlap_slots must match how chunks were built (0 = non-overlapping train default).
    """
    from train.grid import stitch_overlap_predictions

    gated = stitch_overlap_predictions(chunk_gated, overlap_slots=overlap_slots)
    ungated = stitch_overlap_predictions(chunk_ungated, overlap_slots=overlap_slots)
    times = stitch_overlap_predictions(chunk_times, overlap_slots=overlap_slots)
    filled = fill_long_rest_gaps(gated, ungated, times, gap_s=gap_s)
    if repair:
        filled = repair_roll_spans(filled)
    return list(times), filled.tolist() if hasattr(filled, "tolist") else list(filled)
