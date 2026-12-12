#!/usr/bin/env python3
"""Gate for the tick-chart format, over the whole corpus.

For every course of every song:
  A) tick chart vs the parser's own note events: same notes, same class, same time
     (notes snapped off-grid may move by at most half a tick);
  B) round trip: tick chart → TJA text → parser → tick chart gives identical events.

    python workspace/check_tickchart.py            # → reports/tickchart_check.json
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_WS = Path(__file__).resolve().parent
sys.path.insert(0, str(_WS))

from chart_parser import parse_file  # noqa: E402
from tickchart import CHAR_TO_CLASS, TICKS_PER_BEAT, events_of, parse_courses, roundtrip_errors  # noqa: E402

ROOT = _WS.parent


def check_song(tja_rel: str) -> dict:
    path = ROOT / tja_rel
    out = {"tja": tja_rel, "courses": {}}
    try:
        charts = parse_courses(path)
        orig = parse_file(path)
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
        return out
    for name, tc in charts.items():
        c = orig.song.course(name)
        ref = [(e.time_ms, CHAR_TO_CLASS[e.raw_char]) for e in c.events if e.raw_char in CHAR_TO_CLASS]
        got = [(t, cls) for t, cls, _, _ in events_of(tc)]
        a_err = []
        if len(ref) != len(got) + tc.lost:
            a_err.append(f"count {len(ref)} vs {len(got)} (+{tc.lost} lost)")
        else:
            half_tick = 0.5 * 60000.0 / max(float(np.min(tc.bpm)), 1e-3) / TICKS_PER_BEAT
            gi = 0
            for t, cls in ref:
                if gi >= len(got):
                    break
                tg, cg = got[gi]
                if cls != cg or abs(t - tg) > half_tick + 1e-3:
                    if tc.lost:  # alignment broken by a dropped note: report count only
                        break
                    a_err.append(f"{t:.1f}ms {cls} → {tg:.1f}ms {cg}")
                    if len(a_err) > 3:
                        break
                gi += 1
        b_err = roundtrip_errors(tc)
        out["courses"][name] = {
            "notes": tc.n_notes,
            "offgrid": tc.offgrid,
            "lost": tc.lost,
            "ticks": int(len(tc.labels)),
            "vs_parser": a_err,
            "roundtrip": b_err,
        }
    return out


def main() -> None:
    recs = [json.loads(line) for line in (_WS / "data" / "unified.jsonl").open(encoding="utf-8")]
    paths = sorted({r["tja_path"] for r in recs})
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(check_song, paths, chunksize=8))
    tot = {"songs": len(rows), "errors": [r for r in rows if "error" in r]}
    notes = offgrid = lost = 0
    bad_a, bad_b, courses = [], [], 0
    for r in rows:
        for name, c in r.get("courses", {}).items():
            courses += 1
            notes += c["notes"]
            offgrid += c["offgrid"]
            lost += c["lost"]
            if c["vs_parser"]:
                bad_a.append({"tja": r["tja"], "course": name, "err": c["vs_parser"]})
            if c["roundtrip"]:
                bad_b.append({"tja": r["tja"], "course": name, "err": c["roundtrip"]})
    summary = {
        "songs": len(rows),
        "parse_errors": len(tot["errors"]),
        "courses": courses,
        "notes": notes,
        "offgrid_frac": offgrid / max(notes, 1),
        "lost_frac": lost / max(notes, 1),
        "courses_mismatch_vs_parser": len(bad_a),
        "courses_roundtrip_fail": len(bad_b),
    }
    report = {"summary": summary, "parse_errors": tot["errors"], "vs_parser": bad_a, "roundtrip": bad_b}
    (ROOT / "reports" / "tickchart_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
