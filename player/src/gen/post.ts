/** Post-processing of decoded labels, a port of slotnet/generate.py (same order, same defaults).
 * Classes: 0 REST, 1 DON, 2 KA, 3 DON_BIG, 4 KA_BIG, 5 ROLL, 6 ROLL_BIG, 7 BALLOON, 8 BALLOON_BIG, 9 END.
 * pTy: type-head probabilities [N, 9] (class - 1). */

import { N_TYPES } from "./decode.ts";

const DON = 1, DON_BIG = 3, ROLL = 5, ROLL_BIG = 6, END = 9;
const isSustain = (c: number) => c >= 5 && c <= 8;
const isRoll = (c: number) => c === 5 || c === 6;
const isBalloon = (c: number) => c === 7 || c === 8;
const isHit = (c: number) => c >= 1 && c <= 4;
const asHit = (c: number) => (c === ROLL_BIG || c === 8 ? DON_BIG : DON);

export function makePlayable(labels: Int8Array, tpb = 12, maxRollBeats = 8, gapBeats = 0.5): Int8Array {
  const out = labels.slice();
  const gap = Math.round(gapBeats * tpb);
  const maxLen = Math.floor(maxRollBeats * tpb);
  const ev: number[] = [];
  for (let i = 0; i < out.length; i++) if (out[i] > 0) ev.push(i);
  const close = (h: number, nxt: number | null) => {
    let end = nxt === null ? Math.min(h + maxLen, out.length - 1) : Math.min(h + maxLen, nxt - gap);
    if (nxt === null) end = Math.min(end, h + tpb);
    if (end - h >= gap) out[end] = END;
    else out[h] = asHit(out[h]);
  };
  let k = 0;
  while (k < ev.length) {
    const i = ev[k];
    const c = out[i];
    if (c === END) {
      out[i] = 0;
      k++;
      continue;
    }
    if (!isSustain(c)) {
      k++;
      continue;
    }
    let m = k + 1;
    let endK: number | null = null;
    while (m < ev.length && ev[m] - i <= maxLen && !isSustain(out[ev[m]])) {
      if (out[ev[m]] === END) {
        endK = m;
        break;
      }
      m++;
    }
    if (endK !== null) {
      for (let q = k + 1; q < endK; q++) out[ev[q]] = 0;
      const e = ev[endK];
      let nxt: number | null = null;
      for (let q = endK + 1; q < ev.length; q++) {
        if (out[ev[q]] > 0 && out[ev[q]] !== END) {
          nxt = ev[q];
          break;
        }
      }
      if (nxt !== null && nxt - e < gap) {
        out[e] = 0;
        close(i, nxt);
      }
      k = endK + 1;
    } else {
      close(i, k + 1 < ev.length ? ev[k + 1] : null);
      k++;
    }
  }
  return out;
}

export function consolidateSustains(labels: Int8Array, tpb = 12, maxGapBeats = 1, minBeats = 0.5): Int8Array {
  const out = labels.slice();
  const ev: number[] = [];
  for (let i = 0; i < out.length; i++) if (out[i] > 0) ev.push(i);
  let n = 0;
  while (n < ev.length) {
    const i = ev[n];
    if (!isSustain(out[i]) || n + 1 >= ev.length || out[ev[n + 1]] !== END) {
      n++;
      continue;
    }
    const fam = isRoll(out[i]) ? isRoll : isBalloon;
    let m = n + 1;
    while (m + 2 < ev.length && fam(out[ev[m + 1]]) && out[ev[m + 2]] === END && ev[m + 1] - ev[m] <= maxGapBeats * tpb) {
      out[ev[m]] = 0;
      out[ev[m + 1]] = 0;
      m += 2;
    }
    const j = ev[m];
    if (j - i < minBeats * tpb) {
      const big = out[i] === ROLL_BIG || out[i] === 8;
      out[i] = big ? DON_BIG : DON;
      out[j] = 0;
    }
    n = m + 1;
  }
  return out;
}

export function dropAdjacent(labels: Int8Array, pEv: Float32Array, minGap = 2): Int8Array {
  const out = labels.slice();
  let last = -1e9;
  for (let i = 0; i < out.length; i++) {
    if (!isHit(out[i])) continue;
    if (i - last < minGap) {
      if (pEv[i] > pEv[last]) {
        out[last] = 0;
        last = i;
      } else out[i] = 0;
    } else last = i;
  }
  return out;
}

function logFam(pTy: Float32Array, i: number, cls: number[]): number {
  let s = 0;
  for (const c of cls) s += Math.max(pTy[i * N_TYPES + c - 1], 1e-9);
  return Math.log(s);
}

/** Flip the `want` entries of idx with the highest score through mapping. */
function flip(out: Int8Array, idx: number[], score: number[], want: number, mapping: Record<number, number>) {
  if (want <= 0 || !idx.length) return;
  const order = idx.map((_, k) => k).sort((a, b) => score[b] - score[a] || a - b);
  for (const k of order.slice(0, want)) out[idx[k]] = mapping[out[idx[k]]];
}

export function rebalance(labels: Int8Array, pTy: Float32Array, kaShare: number | null, bigShare: number | null, balloonShare: number | null = 0.35): Int8Array {
  const out = labels.slice();
  const hits: number[] = [];
  for (let i = 0; i < out.length; i++) if (isHit(out[i])) hits.push(i);
  const n = hits.length;
  if (n && kaShare !== null) {
    const ka = hits.filter((i) => out[i] === 2 || out[i] === 4);
    const don = hits.filter((i) => out[i] === 1 || out[i] === 3);
    const margin = (i: number) => logFam(pTy, i, [2, 4]) - logFam(pTy, i, [1, 3]);
    const diff = Math.round(kaShare * n) - ka.length;
    if (diff > 0) flip(out, don, don.map(margin), diff, { 1: 2, 3: 4 });
    else flip(out, ka, ka.map((i) => -margin(i)), -diff, { 2: 1, 4: 3 });
  }
  if (n && bigShare !== null) {
    const big = hits.filter((i) => out[i] === 3 || out[i] === 4);
    const small = hits.filter((i) => out[i] === 1 || out[i] === 2);
    const margin = (i: number) => logFam(pTy, i, [3, 4]) - logFam(pTy, i, [1, 2]);
    const diff = Math.round(bigShare * n) - big.length;
    if (diff > 0) flip(out, small, small.map(margin), diff, { 1: 3, 2: 4 });
    else flip(out, big, big.map((i) => -margin(i)), -diff, { 3: 1, 4: 2 });
  }
  const heads: number[] = [];
  for (let i = 0; i < out.length; i++) if (isSustain(out[i])) heads.push(i);
  if (heads.length && balloonShare !== null) {
    const bal = heads.filter((i) => isBalloon(out[i]));
    const rolls = heads.filter((i) => isRoll(out[i]));
    const diff = Math.round(balloonShare * heads.length) - bal.length;
    if (diff > 0) flip(out, rolls, rolls.map((i) => logFam(pTy, i, [7, 8]) - logFam(pTy, i, [5, 6])), diff, { 5: 7, 6: 8 });
  }
  return out;
}

export function addSustains(labels: Int8Array, pTy: Float32Array, rate: number, tpb = 12, minFreeBeats = 2): Int8Array {
  const out = labels.slice();
  const beats = Math.max(1, out.length / tpb);
  let have = 0;
  for (const c of out) if (isSustain(c)) have++;
  const want = Math.round((rate * beats) / 16) - have;
  if (want <= 0) return out;
  const ev: number[] = [];
  for (let i = 0; i < out.length; i++) if (out[i] > 0) ev.push(i);
  const cand: number[] = [], ends: number[] = [], score: number[] = [];
  for (let k = 0; k < ev.length; k++) {
    const nxt = k + 1 < ev.length ? ev[k + 1] : out.length + tpb;
    const i = ev[k];
    if (isHit(out[i]) && nxt - i >= minFreeBeats * tpb && nxt < out.length) {
      cand.push(i);
      ends.push(nxt - Math.floor(tpb / 2));
      let s = 0;
      for (let j = 4; j < 8; j++) s += pTy[i * N_TYPES + j];
      score.push(Math.log(Math.min(Math.max(s, 1e-9), 1)));
    }
  }
  const order = cand.map((_, k) => k).sort((a, b) => score[b] - score[a] || a - b);
  for (const k of order.slice(0, want)) {
    const i = cand[k];
    out[i] = out[i] === 3 || out[i] === 4 ? ROLL_BIG : ROLL;
    out[ends[k]] = END;
  }
  return out;
}

function bars(meas: Int32Array): Map<number, number[]> {
  const m = new Map<number, number[]>();
  for (let i = 0; i < meas.length; i++) {
    if (meas[i] < 0) continue;
    if (!m.has(meas[i])) m.set(meas[i], []);
    m.get(meas[i])!.push(i);
  }
  return m;
}

const sameBar = (out: Int8Array, a: number[], b: number[]) => a.length === b.length && a.every((i, k) => out[i] === out[b[k]]);
const anyOf = (out: Int8Array, a: number[], f: (c: number) => boolean) => a.some((i) => f(out[i]));

export function repeatRate(out: Int8Array, meas: Int32Array, lags = [1, 2, 4], span = bars(meas)): number {
  const full = [...span.keys()].filter((m) => anyOf(out, span.get(m)!, (c) => c !== 0));
  if (full.length < 2) return 0;
  let r = 0;
  for (const m of full) if (lags.some((g) => span.has(m - g) && sameBar(out, span.get(m - g)!, span.get(m)!))) r++;
  return r / full.length;
}

/** feat: per-tick features [N, D] (mel rows at the tick frames). */
export function repeatMotifs(labels: Int8Array, meas: Int32Array, feat: Float32Array, D: number, target: number,
  minSim: Record<number, number> = { 1: 0.7, 2: 0.6, 4: 0.6 }, minOverlap = 0.5): Int8Array {
  const out = labels.slice();
  const N = out.length;
  const span = bars(meas);
  // z-score features per dimension
  const f = new Float32Array(N * D);
  for (let d = 0; d < D; d++) {
    let mu = 0;
    for (let i = 0; i < N; i++) mu += feat[i * D + d];
    mu /= N;
    let v = 0;
    for (let i = 0; i < N; i++) v += (feat[i * D + d] - mu) ** 2;
    const sd = Math.sqrt(v / N) + 1e-6;
    for (let i = 0; i < N; i++) f[i * D + d] = (feat[i * D + d] - mu) / sd;
  }
  const blocked = (a: number[]) => anyOf(out, a, (c) => c >= 5);
  const cands: [number, number, number][] = [];
  for (const [m, a] of span) {
    if (blocked(a) || !anyOf(out, a, (c) => c > 0)) continue;
    for (const lag of Object.keys(minSim).map(Number)) {
      const b = span.get(m - lag);
      if (!b || b.length !== a.length || blocked(b) || !anyOf(out, b, (c) => c > 0)) continue;
      let dot = 0, na = 0, nb = 0;
      for (let k = 0; k < a.length; k++) {
        for (let d = 0; d < D; d++) {
          const x = f[a[k] * D + d], y = f[b[k] * D + d];
          dot += x * y; na += x * x; nb += y * y;
        }
      }
      const sim = dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-9);
      let inter = 0, uni = 0;
      for (let k = 0; k < a.length; k++) {
        const oa = out[a[k]] > 0, ob = out[b[k]] > 0;
        if (oa && ob) inter++;
        if (oa || ob) uni++;
      }
      const jac = inter / Math.max(1, uni);
      if (sim >= minSim[lag] && jac >= minOverlap && !sameBar(out, a, b)) cands.push([sim, m, lag]);
    }
  }
  cands.sort((x, y) => y[0] - x[0] || y[1] - x[1] || y[2] - x[2]);
  for (const [, m, lag] of cands) {
    if (repeatRate(out, meas, [1, 2, 4], span) >= target) break;
    const a = span.get(m)!, b = span.get(m - lag)!;
    if (!blocked(a) && !blocked(b)) a.forEach((i, k) => (out[i] = out[b[k]]));
  }
  return out;
}

/** Hits a balloon needs, per course: the median rate of the dataset's charts per second of balloon
 * (Easy 4.8 ... Ura 12.9 hits/s; within ~15-20% of the chart's own count for half the balloons), at
 * least 2. A flat 4 hits per beat asked 2-2.5x too much on Easy and Normal. */
export const BALLOON_RATE: Record<string, number> = { Easy: 4.8, Normal: 6.0, Hard: 8.5, Oni: 10.7, Edit: 12.9 };

export function balloonCounts(labels: Int8Array, course = "Oni", bpm = 120, tpb = 12): number[] {
  const rate = BALLOON_RATE[course] ?? BALLOON_RATE.Oni;
  const counts: number[] = [];
  let open = -1;
  for (let i = 0; i < labels.length; i++) {
    const c = labels[i];
    if (isBalloon(c)) open = i;
    else if (c === END && open >= 0 && isBalloon(labels[open])) {
      const sec = ((i - open) / tpb) * (60 / bpm);
      counts.push(Math.max(2, Math.round(rate * sec)));
      open = -1;
    } else if (c === END) open = -1;
  }
  return counts;
}

export interface Targets {
  big: number;
  sustain: number;
  repeat: number;
}

/** The generate.py chain after decoding. */
export function postProcess(labels: Int8Array, pEv: Float32Array, pTy: Float32Array, meas: Int32Array, feat: Float32Array, D: number,
  kaShare: number | null, tg: Targets): Int8Array {
  let lab = dropAdjacent(labels, pEv);
  lab = consolidateSustains(makePlayable(lab));
  lab = addSustains(lab, pTy, tg.sustain);
  lab = rebalance(lab, pTy, kaShare, tg.big);
  return repeatMotifs(lab, meas, feat, D, tg.repeat);
}
