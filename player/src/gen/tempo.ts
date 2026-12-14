/** Tempo, beat phase and downbeat of a track from its log-mel (constant tempo, 4/4 assumed). */

export interface Tempo {
  bpm: number;
  /** time (s) of the first downbeat at or after 0 */
  t0: number;
  /** peak/mean sharpness of the beat fold, ~1 = no pulse found */
  strength: number;
}

/** Spectral flux per frame on a [T, nMels] log-mel, local mean removed, half-wave rectified. */
export function onsetEnvelope(mel: Float32Array, nMels: number, bands?: [number, number]): Float32Array {
  const T = mel.length / nMels;
  const [b0, b1] = bands ?? [0, nMels];
  const flux = new Float32Array(T);
  for (let t = 1; t < T; t++) {
    let s = 0;
    const a = t * nMels, p = a - nMels;
    for (let f = b0; f < b1; f++) {
      const d = mel[a + f] - mel[p + f];
      if (d > 0) s += d;
    }
    flux[t] = s / (b1 - b0);
  }
  // subtract a ~1 s moving average
  const w = 50;
  const out = new Float32Array(T);
  let acc = 0;
  const cs = new Float64Array(T + 1);
  for (let t = 0; t < T; t++) cs[t + 1] = cs[t] + flux[t];
  for (let t = 0; t < T; t++) {
    const lo = Math.max(0, t - w), hi = Math.min(T, t + w + 1);
    acc = (cs[hi] - cs[lo]) / (hi - lo);
    out[t] = Math.max(0, flux[t] - acc);
  }
  return out;
}

function autocorr(o: Float32Array, maxLag: number): Float64Array {
  const r = new Float64Array(maxLag + 1);
  for (let L = 0; L <= maxLag; L++) {
    let s = 0;
    for (let t = L; t < o.length; t++) s += o[t] * o[t - L];
    r[L] = s / (o.length - L);
  }
  return r;
}

const BINS = 96;
/** Downbeat / off-beat weights, tuned on 200 constant-BPM charts (downbeat right in 83% of songs
 * with the right tempo; low-band onsets and the off-beat check did not help). */
export const DB_W = { change: 1, third: 0, weak: 0, bar: 1, bar4: 1, low: 0, offbeat: 0, lowBands: 12 };

/** Fold the envelope at period P frames: histogram over phase, circularly smoothed. */
function fold(o: Float32Array, P: number): Float64Array {
  const h = new Float64Array(BINS);
  for (let t = 0; t < o.length; t++) {
    if (o[t] === 0) continue;
    const ph = (t / P) % 1;
    h[Math.floor(ph * BINS) % BINS] += o[t];
  }
  const s = new Float64Array(BINS);
  for (let i = 0; i < BINS; i++) s[i] = 0.25 * h[(i + BINS - 1) % BINS] + 0.5 * h[i] + 0.25 * h[(i + 1) % BINS];
  return s;
}

function peak(h: Float64Array): { ratio: number; phase: number } {
  let best = 0, bi = 0, sum = 0;
  for (let i = 0; i < BINS; i++) {
    sum += h[i];
    if (h[i] > best) { best = h[i]; bi = i; }
  }
  const a = h[(bi + BINS - 1) % BINS], c = h[(bi + 1) % BINS];
  const den = a - 2 * best + c;
  const d = den < 0 ? (0.5 * (a - c)) / den : 0;
  return { ratio: best / (sum / BINS + 1e-9), phase: (((bi + d + 0.5) / BINS) % 1 + 1) % 1 };
}

/** Best period near P0 (±rel), fine search by fold sharpness. */
function refine(o: Float32Array, P0: number, rel: number, steps: number): { P: number; ratio: number; phase: number } {
  let best = { P: P0, ratio: 0, phase: 0 };
  for (let i = -steps; i <= steps; i++) {
    const P = P0 * (1 + (rel * i) / steps);
    const pk = peak(fold(o, P));
    if (pk.ratio > best.ratio) best = { P, ...pk };
  }
  return best;
}

export interface TempoOptions {
  minBpm?: number;
  maxBpm?: number;
  /** log-normal prior on BPM: centre and sigma (natural log) */
  priorBpm?: number;
  priorSigma?: number;
  /** seconds added to the detected beat phase (flux peaks lag the onset) */
  latency?: number;
}

export function estimateTempo(mel: Float32Array, nMels: number, fps: number, opt: TempoOptions = {}): Tempo {
  const minBpm = opt.minBpm ?? 70, maxBpm = opt.maxBpm ?? 300;
  const prior = opt.priorBpm ?? 145, sigma = opt.priorSigma ?? 0.45;
  const o = onsetEnvelope(mel, nMels);
  const maxLag = Math.ceil((60 * fps) / (minBpm / 2));
  const r = autocorr(o, maxLag);
  const ac = (L: number) => {
    const i = Math.floor(L), f = L - i;
    return i + 1 <= maxLag ? r[i] * (1 - f) + r[i + 1] * f : 0;
  };
  // coarse: periodicity at the beat lag and its multiples, BPM grid of 0.5
  const cands: { bpm: number; s: number }[] = [];
  for (let b = minBpm / 2; b <= maxBpm; b += 0.5) {
    const L = (60 * fps) / b;
    let s = ac(L) + 0.5 * ac(2 * L) + 0.33 * ac(3 * L) + 0.25 * ac(4 * L);
    s /= r[0] + 1e-9;
    cands.push({ bpm: b, s });
  }
  // local maxima, strongest few
  const peaks = cands.filter((c, i) => i > 0 && i < cands.length - 1 && c.s >= cands[i - 1].s && c.s >= cands[i + 1].s);
  peaks.sort((a, b) => b.s - a.s);
  const seeds = new Set<number>();
  for (const p of peaks.slice(0, 4)) {
    for (const m of [1, 2, 0.5, 4, 0.25, 1.5, 2 / 3]) {
      const b = p.bpm * m;
      if (b >= minBpm && b <= maxBpm) seeds.add(Math.round(b * 2) / 2);
    }
  }
  let best: { bpm: number; score: number; ratio: number; phase: number; P: number } | null = null;
  for (const b0 of seeds) {
    const P0 = (60 * fps) / b0;
    const coarse = refine(o, P0, 0.006, 6);
    const fine = refine(o, coarse.P, 0.0015, 15);
    const bpm = (60 * fps) / fine.P;
    const lp = Math.log(bpm / prior) / sigma;
    const score = Math.log(fine.ratio) - 0.5 * lp * lp * 0.35;
    if (!best || score > best.score) best = { bpm, score, ratio: fine.ratio, phase: fine.phase, P: fine.P };
  }
  if (!best) return { bpm: 120, t0: 0, strength: 1 };
  // charts mostly use whole BPMs (95% of the dataset): snap when the fold is as sharp there
  const ib = Math.round(best.bpm);
  if (Math.abs(best.bpm - ib) < 0.08 && ib !== best.bpm) {
    const Pi = (60 * fps) / ib;
    const pk = peak(fold(o, Pi));
    if (pk.ratio >= 0.97 * best.ratio) best = { ...best, bpm: ib, P: Pi, ratio: pk.ratio, phase: pk.phase };
  }
  const P = best.P;
  let beat0 = best.phase * P; // frames
  // the sharpest fold can sit on the off-beat (hi-hats, offbeat guitar): beats carry the bass
  const low = onsetEnvelope(mel, nMels, [0, DB_W.lowBands]);
  const sumAt = (env: Float32Array, ph: number) => {
    let s = 0;
    for (let f = ph; f < env.length; f += P) {
      let m = 0;
      for (let d = -2; d <= 2; d++) {
        const i = Math.round(f) + d;
        if (i >= 0 && i < env.length && env[i] > m) m = env[i];
      }
      s += m;
    }
    return s;
  };
  if (DB_W.offbeat && sumAt(low, beat0 + P / 2) > DB_W.offbeat * sumAt(low, beat0)) beat0 = (beat0 + P / 2) % P;
  const t0 = downbeat(mel, nMels, o, P, beat0) / fps + (opt.latency ?? 0);
  const beatSec = P / fps;
  return { bpm: best.bpm, t0: ((t0 % (4 * beatSec)) + 4 * beatSec) % (4 * beatSec), strength: best.ratio };
}

/** Which of the 4 beat phases starts the bar: strongest low-band onsets on beat 1 and 3, changes in
 * harmony on beat 1. Returns the downbeat frame (may be before the first beat in the file). */
function downbeat(mel: Float32Array, nMels: number, o: Float32Array, P: number, beat0: number): number {
  const T = o.length;
  const low = onsetEnvelope(mel, nMels, [0, 12]);
  const nb = Math.floor((T - beat0) / P);
  const at = (env: Float32Array, f: number) => {
    let m = 0;
    for (let d = -2; d <= 2; d++) {
      const i = Math.round(f) + d;
      if (i >= 0 && i < T && env[i] > m) m = env[i];
    }
    return m;
  };
  // per-beat spectrum (mean mel between beats) to measure change at a beat
  const spec: Float32Array[] = [];
  for (let k = 0; k < nb; k++) {
    const a = Math.round(beat0 + k * P), b = Math.round(beat0 + (k + 1) * P);
    const v = new Float32Array(nMels);
    for (let t = a; t < Math.min(b, T); t++) for (let f = 0; f < nMels; f++) v[f] += mel[t * nMels + f];
    for (let f = 0; f < nMels; f++) v[f] /= Math.max(1, b - a);
    spec.push(v);
  }
  const change = (k: number) => {
    if (k < 1 || k >= nb) return 0;
    let s = 0;
    for (let f = 0; f < nMels; f++) s += Math.abs(spec[k][f] - spec[k - 1][f]);
    return s / nMels;
  };
  const barChange = (k: number, w: number) => {
    if (k < w || k + w > nb) return 0;
    let s = 0;
    for (let f = 0; f < nMels; f++) {
      let a = 0, b = 0;
      for (let j = 0; j < w; j++) { a += spec[k + j][f]; b += spec[k - 1 - j][f]; }
      s += Math.abs(a - b) / w;
    }
    return s / nMels;
  };
  let best = 0, bestS = -Infinity;
  const sc: number[] = [];
  for (let d = 0; d < 4; d++) {
    let lo = 0, ch = 0, n = 0;
    for (let k = d; k < nb; k += 4) {
      lo += DB_W.low * at(low, beat0 + k * P) + DB_W.third * at(low, beat0 + (k + 2) * P) - DB_W.weak * (at(low, beat0 + (k + 1) * P) + at(low, beat0 + (k + 3) * P));
      ch += change(k) + DB_W.bar * barChange(k, 2) + DB_W.bar4 * barChange(k, 4);
      n++;
    }
    const s = n ? (lo / n) + DB_W.change * (ch / n) : 0;
    sc.push(s);
    if (s > bestS) { bestS = s; best = d; }
  }
  return beat0 + best * P;
}

export interface BeatTrack {
  /** beat times (s) covering the whole track, ascending */
  beats: Float64Array;
  /** index in `beats` of a downbeat (bars every 4 beats from there) */
  down: number;
  /** median BPM */
  bpm: number;
  /** the tempo drifts: beats differ from a constant grid by more than `constTol` */
  varying: boolean;
  /** BPM of each section when the track changes tempo */
  sections?: number[];
}

export interface TrackOptions {
  /** beats per window, beats committed per window, max phase shift (beats) and period change per window */
  win?: number;
  step?: number;
  maxShift?: number;
  maxRate?: number;
  /** tracked beats must carry this much more onset energy than the constant grid */
  margin?: number;
  /** pick the downbeat again on the tracked beats (default: keep the constant grid's) */
  redownbeat?: boolean;
  /** look for sections in other tempos (default on); they must beat the constant grid by segMargin */
  segments?: boolean;
  segMargin?: number;
  /** Viterbi over windows: window and hop (s), cost of a tempo jump, of a small step, prior sigma */
  segWin?: number;
  segHop?: number;
  segJump?: number;
  segStep?: number;
  segSigma?: number;
  /** a section in another tempo must fit its part of the track this much better than the global tempo */
  secMargin?: number;
  /** shortest section (s) */
  segMin?: number;
  /** half-width in beats of the local linear fit that smooths the tracked beats */
  smooth?: number;
  /** keep the constant grid when the tracked beats stay within this (s) of it for 95% of beats */
  constTol?: number;
  latency?: number;
}

/** Beats that follow tempo drift (live recordings): the constant grid of `tempo` is followed window by
 * window (`win` beats, advancing `step`), each window choosing a small phase shift and period change
 * that best fit the onset envelope around where the previous window predicts the beats; the beats are
 * then smoothed by a local linear fit over ±smooth beats. Returns the constant grid when the result
 * stays within `constTol` of it. */
export function trackBeats(mel: Float32Array, nMels: number, fps: number, tempo: Tempo, opt: TrackOptions = {}): BeatTrack {
  const W = opt.smooth ?? 8, tol = opt.constTol ?? 0.02, lat = opt.latency ?? 0;
  const o = onsetEnvelope(mel, nMels);
  const T = o.length;
  const dur = T / fps;
  const P_s = 60 / tempo.bpm;
  const constBeats: number[] = [];
  for (let t = tempo.t0 % P_s; t < dur + P_s; t += P_s) constBeats.push(t);
  const downConst = Math.round((tempo.t0 - constBeats[0]) / P_s);
  const constRes = { beats: Float64Array.from(constBeats), down: downConst, bpm: tempo.bpm, varying: false };
  // envelope max-pooled over ±2 frames, read at fractional frames
  const env = new Float32Array(T);
  for (let t = 0; t < T; t++) {
    let m = 0;
    for (let d = -2; d <= 2; d++) if (t + d >= 0 && t + d < T && o[t + d] > m) m = o[t + d];
    env[t] = m;
  }
  const at = (sec: number) => {
    const f = (sec - lat) * fps;
    const i = Math.floor(f);
    if (i < 0 || i + 1 >= T) return 0;
    return env[i] * (1 - (f - i)) + env[i + 1] * (f - i);
  };
  const support = (bs: ArrayLike<number>) => {
    let s = 0, m = 0;
    for (let k = 0; k < bs.length; k++) if (bs[k] > 0 && bs[k] < dur) { s += at(bs[k]); m++; }
    return s / Math.max(1, m);
  };
  // real tempo changes (sections in another tempo, ritardando): piecewise constant grids
  let ref = constBeats, sections: number[] | undefined;
  if (opt.segments !== false) {
    const seg = segmentBeats(o, at, fps, tempo.bpm, lat, opt);
    if (seg && support(seg.beats) >= (1 + (opt.segMargin ?? 0.08)) * support(constBeats)) { ref = seg.beats; sections = seg.bpms; }
  }
  const beats = followBeats(ref, at, dur, opt);
  const n = beats.length;
  const fin = (bs: ArrayLike<number>, down: number): BeatTrack => {
    const ints: number[] = [];
    for (let k = 1; k < bs.length; k++) ints.push(bs[k] - bs[k - 1]);
    ints.sort((x, y) => x - y);
    return { beats: Float64Array.from(bs), down, bpm: 60 / ints[ints.length >> 1], varying: true, sections };
  };
  const refDown = () => downbeatOf(mel, nMels, o, ref.map((t) => (t - lat) * fps));
  if (n < 8) return sections ? fin(ref, refDown()) : constRes;
  const sm = new Float64Array(n);
  // the fit does not cross a tempo change of the reference grid
  const ri = (j: number) => (j + 1 < ref.length ? ref[j + 1] - ref[j] : ref[ref.length - 1] - ref[ref.length - 2]);
  const same = (j: number, k: number) => Math.abs(Math.log(ri(j) / ri(k))) < 0.03;
  for (let k = 0; k < n; k++) {
    let a = k, b = k;
    while (a > Math.max(0, k - W) && same(a - 1, k)) a--;
    while (b < Math.min(n - 1, k + W) && same(b, k)) b++;
    if (b - a < 2) { sm[k] = beats[k]; continue; }
    let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
    for (let j = a; j <= b; j++) { sx += j; sy += beats[j]; sxx += j * j; sxy += j * beats[j]; m++; }
    const slope = (m * sxy - sx * sy) / Math.max(1e-9, m * sxx - sx * sx);
    sm[k] = (sy - slope * sx) / m + slope * k;
  }
  // beat k of the tracked grid continues beat k of the constant one: same downbeat index
  const devs: number[] = [];
  for (let k = 0; k < n && k < ref.length; k++) if (sm[k] > 0 && sm[k] < dur) devs.push(Math.abs(sm[k] - ref[k]));
  devs.sort((x, y) => x - y);
  const varying = devs.length > 8 && devs[Math.floor(0.9 * (devs.length - 1))] > tol;
  if (!varying) return sections ? fin(ref, refDown()) : constRes;
  // a window can slip onto the off-beat: keep the tracked beats only when they sit on clearly more
  // onset energy than the reference grid
  if (support(sm) < (1 + (opt.margin ?? 0.05)) * support(ref)) return sections ? fin(ref, refDown()) : constRes;
  return fin(sm, sections || opt.redownbeat ? downbeatOf(mel, nMels, o, Array.from(sm, (t) => (t - lat) * fps)) : downConst % 4);
}

/** downbeat() for beats at arbitrary frames: which of the 4 beat phases starts the bar. */
function downbeatOf(mel: Float32Array, nMels: number, o: Float32Array, bf: number[]): number {
  const T = o.length;
  const nb = bf.length - 1;
  const spec: Float32Array[] = [];
  for (let k = 0; k < nb; k++) {
    const a = Math.max(0, Math.round(bf[k])), b = Math.min(T, Math.round(bf[k + 1]));
    const v = new Float32Array(nMels);
    for (let t = a; t < b; t++) for (let f = 0; f < nMels; f++) v[f] += mel[t * nMels + f];
    for (let f = 0; f < nMels; f++) v[f] /= Math.max(1, b - a);
    spec.push(v);
  }
  const change = (k: number) => {
    if (k < 1 || k >= nb) return 0;
    let s = 0;
    for (let f = 0; f < nMels; f++) s += Math.abs(spec[k][f] - spec[k - 1][f]);
    return s / nMels;
  };
  const barChange = (k: number, w: number) => {
    if (k < w || k + w > nb) return 0;
    let s = 0;
    for (let f = 0; f < nMels; f++) {
      let a = 0, b = 0;
      for (let j = 0; j < w; j++) { a += spec[k + j][f]; b += spec[k - 1 - j][f]; }
      s += Math.abs(a - b) / w;
    }
    return s / nMels;
  };
  let best = 0, bestS = -Infinity;
  for (let d = 0; d < 4; d++) {
    let ch = 0, n = 0;
    for (let k = d; k < nb; k += 4) {
      if (bf[k] < 0 || bf[k] >= T) continue;
      ch += DB_W.change * change(k) + DB_W.bar * barChange(k, 2) + DB_W.bar4 * barChange(k, 4);
      n++;
    }
    const s = n ? ch / n : 0;
    if (s > bestS) { bestS = s; best = d; }
  }
  return best;
}

/** Piecewise constant tempo: per window, the sharpness of the envelope folded at each candidate period
 * (log-spaced BPM states); Viterbi over windows with a cost for a tempo jump, a small one for a step of
 * <= 1% (ritardando as a staircase) and a log-normal prior around the global tempo. Each section of the
 * path gets its own refined period and phase; at a boundary the switch beat maximizes the onset energy
 * on both grids. Null when the path has a single section. */
function segmentBeats(o: Float32Array, at: (sec: number) => number, fps: number, bpm0: number, lat: number,
  opt: TrackOptions): { beats: number[]; bpms: number[] } | null {
  const T = o.length;
  const winF = Math.round((opt.segWin ?? 8) * fps), hopF = Math.round((opt.segHop ?? 1) * fps);
  if (T < winF * 2) return null;
  const jump = opt.segJump ?? 6, stepC = opt.segStep ?? 0.5, sig = opt.segSigma ?? 0.25;
  const minLen = (opt.segMin ?? 10) * fps;
  // states: BPM from 0.6x to 1.6x of the global tempo, 0.5% apart
  const ratio = 1.005;
  const lo = Math.log(0.6), hi = Math.log(1.6);
  const S = Math.floor((hi - lo) / Math.log(ratio)) + 1;
  const sBpm = Float64Array.from({ length: S }, (_, i) => bpm0 * Math.exp(lo + i * Math.log(ratio)));
  const nW = Math.floor((T - winF) / hopF) + 1;
  const em = new Float64Array(nW * S);
  const h = new Float64Array(BINS);
  for (let w = 0; w < nW; w++) {
    const a = w * hopF;
    let tot = 0;
    for (let t = a; t < a + winF; t++) tot += o[t];
    for (let i = 0; i < S; i++) {
      const P = (60 * fps) / sBpm[i];
      h.fill(0);
      for (let t = a; t < a + winF; t++) if (o[t]) h[Math.floor(((t / P) % 1) * BINS) % BINS] += o[t];
      let best = 0;
      for (let b = 0; b < BINS; b++) {
        const v = 0.25 * h[(b + BINS - 1) % BINS] + 0.5 * h[b] + 0.25 * h[(b + 1) % BINS];
        if (v > best) best = v;
      }
      const lp = Math.log(sBpm[i] / bpm0) / sig;
      em[w * S + i] = Math.log(best / (tot / BINS + 1e-9) + 1e-9) * 4 - 0.5 * lp * lp;
    }
  }
  // Viterbi
  let cur = em.slice(0, S);
  const back = new Int32Array(nW * S);
  for (let w = 1; w < nW; w++) {
    let bi = 0;
    for (let i = 1; i < S; i++) if (cur[i] > cur[bi]) bi = i;
    const nxt = new Float64Array(S);
    for (let i = 0; i < S; i++) {
      let b = cur[bi] - jump, arg = bi;
      for (let d = -2; d <= 2; d++) {
        const j = i + d;
        if (j < 0 || j >= S) continue;
        const v = cur[j] - (d ? stepC : 0);
        if (v > b) { b = v; arg = j; }
      }
      nxt[i] = b + em[w * S + i];
      back[w * S + i] = arg;
    }
    cur = nxt;
  }
  let st = 0;
  for (let i = 1; i < S; i++) if (cur[i] > cur[st]) st = i;
  const path = new Int32Array(nW);
  for (let w = nW - 1; w >= 0; w--) { path[w] = st; if (w) st = back[w * S + st]; }
  // sections: runs whose tempo stays within 2%; short ones merge into a neighbour
  type Sec = { a: number; b: number; bpm: number };
  let secs: Sec[] = [];
  for (let w = 0; w < nW; w++) {
    const c = w * hopF + winF / 2, b = sBpm[path[w]];
    const last = secs[secs.length - 1];
    if (last && Math.abs(Math.log(b / last.bpm)) < 0.02) { last.b = c + hopF; }
    else secs.push({ a: c, b: c + hopF, bpm: b });
  }
  let changed = true;
  while (changed && secs.length > 1) {
    changed = false;
    let k = -1, len = Infinity;
    for (let i = 0; i < secs.length; i++) if (secs[i].b - secs[i].a < minLen && secs[i].b - secs[i].a < len) { k = i; len = secs[i].b - secs[i].a; }
    if (k < 0) break;
    const j = k === 0 ? 1 : k === secs.length - 1 ? k - 1
      : Math.abs(Math.log(secs[k - 1].bpm / secs[k].bpm)) < Math.abs(Math.log(secs[k + 1].bpm / secs[k].bpm)) ? k - 1 : k + 1;
    const m = secs[Math.min(j, k)], n = secs[Math.max(j, k)];
    const keep = n.b - n.a > m.b - m.a ? n.bpm : m.bpm;
    secs.splice(Math.min(j, k), 2, { a: m.a, b: n.b, bpm: keep });
    changed = true;
  }
  // neighbours within 2% after merging
  secs = secs.reduce<Sec[]>((acc, s) => {
    const l = acc[acc.length - 1];
    if (l && Math.abs(Math.log(s.bpm / l.bpm)) < 0.02) l.b = s.b; else acc.push({ ...s });
    return acc;
  }, []);
  const regrid = (s: Sec) => {
    const a = Math.max(0, Math.round(s.a));
    const sub = o.subarray(a, Math.min(T, Math.round(s.b)));
    const c = refine(sub, (60 * fps) / s.bpm, 0.012, 12);
    const f = refine(sub, c.P, 0.0015, 10);
    return { P: f.P, ph: a + f.phase * f.P };
  };
  // mean onset energy of a grid's beats inside [a, b) frames
  const local = (g: { P: number; ph: number }, a: number, b: number) => {
    let sum = 0, m = 0;
    for (let f = g.ph + Math.ceil((a - g.ph) / g.P) * g.P; f < b; f += g.P) { sum += at(f / fps + lat); m++; }
    return sum / Math.max(1, m);
  };
  // a section in another tempo has to fit its part of the track clearly better than the global tempo
  const glob = regrid({ a: 0, b: T, bpm: bpm0 });
  const margin = opt.secMargin ?? 0.2;
  let any = false;
  for (const s of secs) {
    if (Math.abs(Math.log(s.bpm / bpm0)) < 0.02) continue;
    const a = Math.max(0, s.a), b = Math.min(T, s.b);
    if (local(regrid(s), a, b) < (1 + margin) * local(glob, a, b)) { s.bpm = bpm0; any = true; }
  }
  if (any) secs = secs.reduce<Sec[]>((acc, s) => {
    const l = acc[acc.length - 1];
    if (l && Math.abs(Math.log(s.bpm / l.bpm)) < 0.02) l.b = s.b; else acc.push({ ...s });
    return acc;
  }, []);
  if (secs.length < 2) return null;
  secs[0].a = 0; secs[secs.length - 1].b = T;
  for (let i = 1; i < secs.length; i++) secs[i].a = secs[i - 1].b;
  // per section: refined period and phase (frames)
  const grids = secs.map(regrid);
  // beats of grid i at times (s)
  const gb = (i: number, t: number) => (grids[i].ph + Math.round(((t - lat) * fps - grids[i].ph) / grids[i].P) * grids[i].P) / fps + lat;
  const beats: number[] = [];
  const P0s = grids[0].P / fps;
  let t = gb(0, 0);
  while (t > 0) t -= P0s; // the grid covers the start
  for (let i = 0; i < secs.length; i++) {
    const P = grids[i].P / fps;
    if (i > 0) t = gb(i, t + 0.5 * P); // first beat of the new grid at least half a beat later
    if (i > 0 && t <= beats[beats.length - 1] + 0.5 * P) t += P;
    const end = i + 1 < secs.length ? secs[i].b / fps : T / fps + P;
    if (i + 1 < secs.length) {
      // switch beat: best energy on grid i before it and grid i+1 after it, ±6 s around the boundary
      const Pn = grids[i + 1].P / fps;
      const w0 = end - 6, w1 = end + 6;
      let bestX = end, bestS = -Infinity;
      for (let x = t; x < w1; x += P) {
        if (x < w0) continue;
        let s = 0;
        for (let y = Math.max(t, w0); y <= x + 1e-9; y += P) s += at(y);
        let y = gb(i + 1, x + 0.5 * Pn);
        if (y <= x + 0.5 * Pn - 1e-9) y += Pn;
        for (; y < w1; y += Pn) s += at(y);
        if (s > bestS) { bestS = s; bestX = x; }
      }
      for (; t <= bestX + 1e-9; t += P) beats.push(t);
      t = bestX;
    } else {
      for (; t < end; t += P) beats.push(t);
    }
  }
  return { beats, bpms: grids.map((g) => (60 * fps) / g.P) };
}

/** Follow `ref` beats window by window: each window of `win` reference beats is shifted (<= maxShift
 * beat) and stretched (<= maxRate) to fit the onset envelope, `step` beats are committed, and the
 * stretch carries over. With a constant `ref` this follows slow drift of a constant tempo. */
function followBeats(ref: number[], at: (sec: number) => number, dur: number, opt: TrackOptions): number[] {
  const win = opt.win ?? 16, step = opt.step ?? 4, maxShift = opt.maxShift ?? 0.12, maxRate = opt.maxRate ?? 0.02;
  const nShift = 12, nRate = 8;
  const out: number[] = [];
  let k = 0, anchor = ref[0], rate = 1;
  while (k + 1 < ref.length && anchor < dur + (ref[k + 1] - ref[k])) {
    const P = (ref[k + 1] - ref[k]) * rate;
    const m = Math.min(win, ref.length - k);
    let best = -Infinity, bd = 0, br = rate;
    for (let i = -nShift; i <= nShift; i++) {
      const d = (maxShift * P * i) / nShift;
      for (let r = -nRate; r <= nRate; r++) {
        const rr = rate * (1 + (maxRate * r) / nRate);
        let s = 0;
        for (let j = 0; j < m; j++) s += at(anchor + d + (ref[k + j] - ref[k]) * rr);
        s -= 0.02 * m * ((i / nShift) ** 2 + (r / nRate) ** 2);
        if (s > best) { best = s; bd = d; br = rr; }
      }
    }
    const c = Math.min(step, ref.length - 1 - k);
    for (let j = 0; j < c; j++) out.push(anchor + bd + (ref[k + j] - ref[k]) * br);
    anchor = anchor + bd + (ref[k + c] - ref[k]) * br;
    rate = br;
    k += c;
  }
  return out;
}
