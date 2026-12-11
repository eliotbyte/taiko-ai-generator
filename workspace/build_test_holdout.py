#!/usr/bin/env python3
"""
Pick stratified test holdout songs (never used in training).

Outputs workspace/data/test_holdout.json:
  golden_ids  — 10 songs for manual play-test (subset of test)
  test_ids    — 50 songs for unbiased metrics
  songs       — metadata per id

Selection: eligible pool → diversity buckets → greedy max-coverage pick (seeded).

Usage:
  python workspace/build_test_holdout.py
  python workspace/build_test_holdout.py --test-size 60 --golden-size 12 --write
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_WS = _ROOT / "workspace"
if str(_WS) not in sys.path:
    sys.path.insert(0, str(_WS))

from train.songs import (  # noqa: E402
    GENRE_PATH,
    SECTION_PATH,
    UNIFIED_PATH,
    load_excluded_overrun_ids,
    load_id_set,
    load_unified_index,
)

OUT = _WS / "data" / "test_holdout.json"
REPORT = _ROOT / "reports" / "test_holdout.md"

# ESE folder names (from unified.jsonl `pack` field)
PACK_ORDER = (
    "01 Pop",
    "02 Anime",
    "03 Vocaloid",
    "04 Children and Folk",
    "05 Variety",
    "06 Classical",
    "07 Game Music",
    "09 Namco Original",
)

DURATION_SHORT = 90.0
DURATION_LONG = 180.0
MIN_NORMAL_NOTES = 20


@dataclass
class Candidate:
    id: str
    pack: str
    duration_sec: float
    bpm: float
    has_bpmchange: bool
    normal_notes: int
    easy_notes: int
    oni_notes: int
    type_diversity: int
    has_gogo: bool
    has_scroll_change: bool
    has_genre_context: bool
    has_section_context: bool
    duration_bucket: str
    bpm_bucket: str
    score: float = 0.0
    tags: list[str] = field(default_factory=list)


def duration_bucket(sec: float) -> str:
    if sec < DURATION_SHORT:
        return "short"
    if sec < DURATION_LONG:
        return "mid"
    return "long"


def bpm_bucket(bpm: float) -> str:
    if bpm < 100:
        return "slow"
    if bpm < 150:
        return "mid"
    return "fast"


def type_diversity(rec: dict, diff: str = "Normal") -> int:
    types = {e["type"] for e in rec["difficulties"][diff]["events"]}
    return len(types)


def has_gogo(rec: dict) -> bool:
    for diff in ("Easy", "Normal", "Hard", "Oni"):
        for e in rec["difficulties"][diff]["events"]:
            if e.get("gogo"):
                return True
    return False


def scroll_range(rec: dict) -> float:
    scrolls = []
    for diff in ("Easy", "Normal", "Hard", "Oni"):
        scrolls.extend(e.get("scroll", 1.0) for e in rec["difficulties"][diff]["events"])
    if not scrolls:
        return 0.0
    return max(scrolls) - min(scrolls)


def build_candidates(*, require_context: bool = False) -> list[Candidate]:
    unified = load_unified_index()
    excluded = load_excluded_overrun_ids()
    genre_ids = load_id_set(GENRE_PATH) if require_context else None
    section_ids = load_id_set(SECTION_PATH) if require_context else None

    genre_ids = load_id_set(GENRE_PATH)
    section_ids = load_id_set(SECTION_PATH)

    out: list[Candidate] = []
    for sid, rec in unified.items():
        if sid in excluded:
            continue
        if require_context and (
            sid not in genre_ids or sid not in section_ids  # type: ignore[operator]
        ):
            continue
        pack = rec.get("pack", "")
        if pack not in PACK_ORDER:
            continue
        diffs = rec.get("difficulties", {})
        if not all(d in diffs and diffs[d].get("note_count", 0) >= MIN_NORMAL_NOTES for d in ("Easy", "Normal")):
            continue
        normal_n = int(diffs["Normal"]["note_count"])
        easy_n = int(diffs["Easy"]["note_count"])
        oni_n = int(diffs.get("Oni", {}).get("note_count", 0))
        sr = scroll_range(rec)
        c = Candidate(
            id=sid,
            pack=pack,
            duration_sec=float(rec["duration_sec"]),
            bpm=float(rec["bpm"]),
            has_bpmchange=bool(rec.get("has_bpmchange")),
            normal_notes=normal_n,
            easy_notes=easy_n,
            oni_notes=oni_n,
            type_diversity=type_diversity(rec),
            has_gogo=has_gogo(rec),
            has_scroll_change=sr > 0.01,
            has_genre_context=sid in genre_ids,
            has_section_context=sid in section_ids,
            duration_bucket=duration_bucket(float(rec["duration_sec"])),
            bpm_bucket=bpm_bucket(float(rec["bpm"])),
        )
        out.append(c)
    return out


def candidate_score(c: Candidate) -> float:
    """Higher = better holdout exemplar (not 'easier to predict')."""
    s = 0.0
    s += min(c.type_diversity, 8) * 2.0
    s += 1.5 if c.has_gogo else 0.0
    s += 1.0 if c.has_scroll_change else 0.0
    s += 1.0 if c.has_bpmchange else 0.0
    # prefer non-trivial charts
    s += math.log1p(c.normal_notes) * 0.3
    # mild preference for mid duration (most common live case)
    if c.duration_bucket == "mid":
        s += 0.5
    return s


def coverage_key(c: Candidate) -> tuple:
    return (
        c.pack,
        c.duration_bucket,
        "vbp" if c.has_bpmchange else "cbpm",
        c.bpm_bucket,
    )


def greedy_select(
    pool: list[Candidate],
    n: int,
    *,
    seed: int,
    min_per_pack: int = 3,
    min_variable_bpm: int = 8,
    max_variable_bpm: int = 20,
) -> list[Candidate]:
    """Pick n songs maximizing bucket coverage; deterministic tie-break."""
    if n >= len(pool):
        return sorted(pool, key=lambda x: x.id)

    for c in pool:
        c.score = candidate_score(c)

    by_pack: dict[str, list[Candidate]] = defaultdict(list)
    for c in pool:
        by_pack[c.pack].append(c)
    for pack in by_pack:
        by_pack[pack].sort(key=lambda x: (-x.score, x.id))

    selected: list[Candidate] = []
    used: set[str] = set()

    # Phase 1: at least min_per_pack from every pack (best scored)
    for pack in PACK_ORDER:
        for c in by_pack.get(pack, [])[:min_per_pack]:
            if len(selected) >= n:
                break
            if c.id not in used:
                selected.append(c)
                used.add(c.id)

    vbp_count = sum(1 for c in selected if c.has_bpmchange)

    # Phase 2: boost variable BPM if under quota
    if vbp_count < min_variable_bpm:
        for c in sorted(pool, key=lambda x: (-x.score, x.id)):
            if len(selected) >= n or vbp_count >= min_variable_bpm:
                break
            if c.id in used or not c.has_bpmchange:
                continue
            selected.append(c)
            used.add(c.id)
            vbp_count += 1

    covered: set[tuple] = {coverage_key(c) for c in selected}
    pack_counts: Counter[str] = Counter(c.pack for c in selected)
    remaining = [c for c in pool if c.id not in used]
    target_per_pack = max(min_per_pack, n // len(PACK_ORDER))

    while len(selected) < n and remaining:
        best: Candidate | None = None
        best_gain = -1.0
        best_key: tuple = ()

        for c in remaining:
            gain = 0.0
            key = coverage_key(c)
            if key not in covered:
                gain += 3.0
            if pack_counts[c.pack] < target_per_pack:
                gain += 2.0
            if c.has_bpmchange and vbp_count < min_variable_bpm:
                gain += 2.5
            if c.has_bpmchange and vbp_count >= max_variable_bpm:
                gain -= 10.0
            gain += c.score * 0.1
            tie = (-gain, -c.score, c.id)
            if gain > best_gain or (gain == best_gain and tie < best_key):
                best_gain = gain
                best = c
                best_key = tie

        if best is None:
            break
        if best.has_bpmchange and vbp_count >= max_variable_bpm:
            remaining = [c for c in remaining if c.id != best.id]
            continue
        selected.append(best)
        used.add(best.id)
        covered.add(coverage_key(best))
        pack_counts[best.pack] += 1
        if best.has_bpmchange:
            vbp_count += 1
        remaining = [c for c in remaining if c.id not in used]

    return sorted(selected, key=lambda x: (PACK_ORDER.index(x.pack), x.id))


def pick_golden(test: list[Candidate], n: int) -> list[Candidate]:
    """One-ish per pack + must include variable BPM and short/long."""
    golden: list[Candidate] = []
    used: set[str] = set()

    def take(pred, limit: int = 1) -> None:
        nonlocal golden
        for c in sorted(test, key=lambda x: (-x.score, x.id)):
            if len(golden) >= n:
                return
            if c.id in used:
                continue
            if pred(c):
                golden.append(c)
                used.add(c.id)
                if limit > 0 and sum(1 for g in golden if pred(g)) >= limit:
                    return

    # one per pack first
    for pack in PACK_ORDER:
        for c in test:
            if c.pack == pack and c.id not in used:
                golden.append(c)
                used.add(c.id)
                break
    take(lambda c: c.has_bpmchange, limit=3)
    take(lambda c: c.duration_bucket == "short", limit=2)
    take(lambda c: c.duration_bucket == "long", limit=2)
    take(lambda c: c.type_diversity >= 5, limit=4)

    for c in sorted(test, key=lambda x: (-x.score, x.id)):
        if len(golden) >= n:
            break
        if c.id not in used:
            golden.append(c)
            used.add(c.id)

    return golden[:n]


def song_meta(c: Candidate) -> dict:
    return {
        "pack": c.pack,
        "duration_sec": round(c.duration_sec, 2),
        "bpm": c.bpm,
        "has_bpmchange": c.has_bpmchange,
        "normal_notes": c.normal_notes,
        "easy_notes": c.easy_notes,
        "oni_notes": c.oni_notes,
        "type_diversity": c.type_diversity,
        "has_gogo": c.has_gogo,
        "has_scroll_change": c.has_scroll_change,
        "has_genre_context": c.has_genre_context,
        "has_section_context": c.has_section_context,
        "duration_bucket": c.duration_bucket,
        "bpm_bucket": c.bpm_bucket,
        "score": round(c.score, 3),
    }


def write_report(payload: dict, path: Path) -> None:
    lines = [
        "# Test holdout selection",
        "",
        f"**Date:** {payload['created']}",
        f"**Seed:** {payload['seed']}",
        f"**Golden:** {len(payload['golden_ids'])} (manual play-test)",
        f"**Test:** {len(payload['test_ids'])} (metrics only)",
        "",
        "## Rules",
        "",
        "- Never include in `train_ids` or early-stop `val` selection",
        "- `golden_ids` ⊆ `test_ids`",
        "- Eligible: full quad, genre+section context, no chart overrun",
        "",
        "## Pack distribution (test)",
        "",
    ]
    packs = Counter(payload["songs"][i]["pack"] for i in payload["test_ids"])
    for pack in PACK_ORDER:
        lines.append(f"- {pack}: {packs.get(pack, 0)}")
    vbp = sum(1 for i in payload["test_ids"] if payload["songs"][i]["has_bpmchange"])
    lines.extend(
        [
            "",
            f"**Variable BPM:** {vbp} / {len(payload['test_ids'])}",
            "",
            "## Golden set (play-test)",
            "",
        ]
    )
    for sid in payload["golden_ids"]:
        m = payload["songs"][sid]
        lines.append(
            f"- `{sid}` — {m['pack']}, {m['duration_sec']}s, "
            f"BPM {m['bpm']}, vbp={m['has_bpmchange']}, types={m['type_diversity']}"
        )
    lines.extend(["", "## Full test ids", ""])
    for sid in payload["test_ids"]:
        m = payload["songs"][sid]
        g = " ★" if sid in payload["golden_ids"] else ""
        lines.append(f"- `{sid}`{g}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build stratified test holdout")
    ap.add_argument("--test-size", type=int, default=50)
    ap.add_argument("--golden-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write", action="store_true", help="write JSON + report")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    pool = build_candidates()
    print(f"eligible_candidates={len(pool)}")

    min_vbp = max(6, int(args.test_size * 0.25))
    max_vbp = max(min_vbp + 2, int(args.test_size * 0.40))
    test = greedy_select(
        pool, args.test_size, seed=args.seed, min_variable_bpm=min_vbp, max_variable_bpm=max_vbp
    )
    golden = pick_golden(test, args.golden_size)

    songs = {c.id: song_meta(c) for c in test}
    payload = {
        "schema_version": 1,
        "created": date.today().isoformat(),
        "seed": args.seed,
        "golden_ids": [c.id for c in golden],
        "test_ids": [c.id for c in test],
        "all_holdout_ids": [c.id for c in test],
        "rules": (
            "Songs in test_ids are excluded from all training runs. "
            "golden_ids are the play-test subset. Do not tune on test."
        ),
        "songs": songs,
    }

    packs = Counter(c.pack for c in test)
    vbp = sum(1 for c in test if c.has_bpmchange)
    print(f"test_size={len(test)} golden_size={len(golden)} variable_bpm={vbp}")
    print("per_pack:", dict(packs))

    print("\n=== GOLDEN (play-test) ===")
    for c in golden:
        print(f"  {c.id}  [{c.pack}] {c.duration_sec:.0f}s bpm={c.bpm:.0f} vbp={c.has_bpmchange}")

    if args.write:
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        write_report(payload, REPORT)
        print(f"\nwrote {args.out}")
        print(f"wrote {REPORT}")
    else:
        print("\n(dry run — pass --write to save)")


if __name__ == "__main__":
    main()
