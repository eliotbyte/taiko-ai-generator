/** Song metadata on the generated grid: beat tokens for meta.onnx (as slotnet/meta.py beat_pool),
 * gogo sections, star levels, demo start, and TJA score values. */

import { TICKS_PER_BAR, TPB, type Grid } from "./grid.ts";

/** One token per beat: mean and max of the frame features over [beat, next beat) and the mean
 * log-mel. Returns x [B * (2D + M)], the beat-in-bar of each beat and the tick of each beat. */
export function beatTokens(feats: Float32Array, D: number, mel: Float32Array, M: number, grid: Grid) {
  const T = feats.length / D;
  const ticks: number[] = [];
  for (let i = 0; i < grid.n; i += TPB) ticks.push(i);
  const B = ticks.length;
  const W = 2 * D + M;
  const x = new Float32Array(B * W);
  const beat = new Int32Array(B);
  const step = B > 1 ? grid.frames[ticks[1]] - grid.frames[ticks[0]] : 50;
  for (let b = 0; b < B; b++) {
    const a = Math.min(Math.max(grid.frames[ticks[b]], 0), T - 1);
    const e = Math.min(Math.max(b + 1 < B ? grid.frames[ticks[b + 1]] : a + step, a + 1), T);
    const o = b * W;
    x.fill(-Infinity, o + D, o + 2 * D);
    for (let t = a; t < e; t++) {
      for (let k = 0; k < D; k++) {
        const v = feats[t * D + k];
        x[o + k] += v;
        if (v > x[o + D + k]) x[o + D + k] = v;
      }
      for (let k = 0; k < M; k++) x[o + 2 * D + k] += mel[t * M + k];
    }
    const n = e - a;
    for (let k = 0; k < D; k++) x[o + k] /= n;
    for (let k = 0; k < M; k++) x[o + 2 * D + k] /= n;
    beat[b] = grid.beat[ticks[b]];
  }
  return { x, beat, ticks, B, W };
}

/** Gogo per beat from probabilities: smoothed, sections shorter than 2 bars dropped, gaps shorter
 * than 2 bars filled (holdout: same F1 as 1 bar, 2 sections per song instead of 3.3; GT 3), edges moved to the nearest bar line when within a beat. → per tick 0/1. */
export function gogoTicks(p: Float32Array, grid: Grid): Uint8Array {
  const B = p.length;
  const on = new Uint8Array(B);
  for (let b = 0; b < B; b++) {
    const s = (p[Math.max(0, b - 1)] + p[b] + p[Math.min(B - 1, b + 1)]) / 3;
    on[b] = s > 0.5 ? 1 : 0;
  }
  const runs = (v: number) => {
    const r: [number, number][] = [];
    for (let b = 0; b < B; ) {
      if (on[b] !== v) { b++; continue; }
      let e = b;
      while (e < B && on[e] === v) e++;
      r.push([b, e]);
      b = e;
    }
    return r;
  };
  for (const [a, e] of runs(1)) if (e - a < 8) on.fill(0, a, e);
  for (const [a, e] of runs(0)) if (a > 0 && e < B && e - a < 8) on.fill(1, a, e);
  const snap = (b: number) => {
    const r = b % 4;
    return r === 1 ? b - 1 : r === 3 ? b + 1 : b;
  };
  const out = new Uint8Array(grid.n);
  for (const [a, e] of runs(1)) {
    const s = Math.max(0, snap(a)), f = Math.min(B, snap(e));
    out.fill(1, s * TPB, Math.min(grid.n, f * TPB));
  }
  return out;
}

export const COURSE_ORDER = ["Easy", "Normal", "Hard", "Oni", "Edit"];

/** Star level per course from the level distributions [courses, 10] (classes 1..10): the
 * expected level, then made increasing Easy < Normal < Hard < Oni where there is room, Ura >= Oni. */
export function pickLevels(prob: Float32Array, courses: string[], maxLevel = 10): Record<string, number> {
  const exp: Record<string, number> = {};
  courses.forEach((c, ci) => {
    let s = 0;
    for (let l = 0; l < maxLevel; l++) s += prob[ci * maxLevel + l] * (l + 1);
    exp[c] = s;
  });
  const out: Record<string, number> = {};
  for (const c of courses) out[c] = Math.min(maxLevel, Math.max(1, Math.round(exp[c])));
  const chain = ["Easy", "Normal", "Hard", "Oni"].filter((c) => c in out);
  for (let i = 1; i < chain.length; i++) out[chain[i]] = Math.max(out[chain[i]], Math.min(maxLevel, out[chain[i - 1]] + 1));
  for (let i = chain.length - 2; i >= 0; i--) out[chain[i]] = Math.min(out[chain[i]], Math.max(1, out[chain[i + 1]] - 1));
  if ("Edit" in out && "Oni" in out) out.Edit = Math.max(out.Edit, out.Oni);
  return out;
}

/** SCOREMODE 2 (AC15) values for one course, aiming at ~1,000,000 for an all-GOOD full combo:
 * a note scores (INIT + DIFF * k) with k = 0, 1, 2, 4, 8 from combo 10, 30, 50, 100; big notes x2,
 * gogo x1.2; DIFF ~ INIT / 4 as in the official charts of that era. The second INIT value is the
 * shin-uchi score per note (1,000,000 / notes). Rolls and balloons are left out. */
export function scoreValues(labels: Int8Array, gogo: Uint8Array | null): { init: number; diff: number; shin: number } {
  let s = 0, n = 0;
  for (let i = 0; i < labels.length; i++) {
    const v = labels[i];
    if (v < 1 || v > 4) continue;
    const k = n < 9 ? 0 : n < 29 ? 1 : n < 49 ? 2 : n < 99 ? 4 : 8;
    s += (1 + k / 4) * (v >= 3 ? 2 : 1) * (gogo?.[i] ? 1.2 : 1);
    n++;
  }
  if (!n) return { init: 1000, diff: 250, shin: 1000 };
  const init = Math.max(10, Math.floor(1e6 / s / 10) * 10);
  return { init, diff: Math.max(10, Math.round(init / 40) * 10), shin: Math.ceil(1e6 / n / 10) * 10 };
}

/** Time (s, on the cut) of the beat the demo should start at: the most likely beat outside the first
 * 15% of the song, moved to the start of its bar. The model often rates the intro about as high as
 * the chorus; in the dataset 95% of the demos start after the first 4% of the song and 75% after
 * the first 27%. */
export function demoStart(demoLogits: Float32Array, grid: Grid): number {
  const from = Math.floor(demoLogits.length * 0.15);
  let best = from;
  for (let b = from + 1; b < demoLogits.length; b++) if (demoLogits[b] > demoLogits[best]) best = b;
  const tick = Math.floor((best * TPB) / TICKS_PER_BAR) * TICKS_PER_BAR;
  return Math.max(0, grid.times[Math.min(tick, grid.n - 1)]);
}
