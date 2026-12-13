/** Picks the part of a long track to chart, on bar lines: from the first sound to the end of a
 * section (a bar where the music changes, preferring 8- and 4-bar phrases and a drop in energy),
 * at most maxLen seconds. Taiko songs are mostly TV-size, 1:30-2:15. */

export interface TrimInput {
  /** log-mel [T, nMels], training normalisation (~[-1, 1]) */
  mel: Float32Array;
  nMels: number;
  fps: number;
  duration: number;
  bpm: number;
  /** first downbeat (s) */
  t0: number;
}

export interface Trim {
  start: number;
  end: number;
  /** fade-out after `end` (s); 0 = the track ends there by itself */
  fade: number;
}

export interface TrimOptions {
  maxLen?: number;
  minLen?: number;
}

/** Mean mel level per frame, smoothed over ~0.5 s. */
function loudness(mel: Float32Array, nMels: number): Float32Array {
  const T = mel.length / nMels;
  const l = new Float32Array(T);
  for (let t = 0; t < T; t++) {
    let s = 0;
    for (let f = 0; f < nMels; f++) s += mel[t * nMels + f];
    l[t] = s / nMels;
  }
  return l;
}

/** Bar lines (s) of the 4/4 grid inside the track. */
export function barLines(inp: TrimInput): number[] {
  const bar = (4 * 60) / inp.bpm;
  const out: number[] = [];
  let t = inp.t0 % bar;
  for (; t <= inp.duration + 1e-6; t += bar) out.push(t);
  return out;
}

/** Per bar: mean loudness and mean mel vector (for section changes). */
function barStats(inp: TrimInput, bars: number[]) {
  const { mel, nMels, fps } = inp;
  const T = mel.length / nMels;
  const energy: number[] = [], spec: Float32Array[] = [];
  for (let b = 0; b + 1 < bars.length; b++) {
    const a = Math.max(0, Math.round(bars[b] * fps)), e = Math.min(T, Math.round(bars[b + 1] * fps));
    const v = new Float32Array(nMels);
    let en = 0;
    for (let t = a; t < e; t++) for (let f = 0; f < nMels; f++) v[f] += mel[t * nMels + f];
    for (let f = 0; f < nMels; f++) {
      v[f] /= Math.max(1, e - a);
      en += v[f];
    }
    energy.push(en / nMels);
    spec.push(v);
  }
  return { energy, spec };
}

export function autoTrim(inp: TrimInput, opt: TrimOptions = {}): Trim {
  const maxLen = opt.maxLen ?? 135, minLen = opt.minLen ?? 75;
  const bars = barLines(inp);
  const bar = (4 * 60) / inp.bpm;
  const loud = loudness(inp.mel, inp.nMels);
  const T = loud.length;
  // sound = louder than 25% of the way from the quietest to the median level
  const sorted = Float32Array.from(loud).sort();
  const thr = sorted[Math.floor(T * 0.02)] + 0.25 * (sorted[Math.floor(T / 2)] - sorted[Math.floor(T * 0.02)]);
  let first = 0, last = T - 1;
  while (first < T - 1 && loud[first] < thr) first++;
  while (last > first && loud[last] < thr) last--;
  const soundStart = first / inp.fps, soundEnd = (last + 1) / inp.fps;
  // start on the bar line at or just before the first sound (a pickup inside that bar is kept)
  let sb = 0;
  while (sb + 1 < bars.length && bars[sb + 1] <= soundStart + 0.05) sb++;
  const start = Math.max(0, Math.min(bars[sb], soundStart));
  if (soundEnd - start <= maxLen) return { start, end: Math.min(inp.duration, soundEnd + 0.5), fade: 0 };

  const { energy, spec } = barStats(inp, bars);
  const nb = energy.length;
  const change = (b: number, w: number) => {
    if (b - w < 0 || b + w > nb) return 0;
    let s = 0;
    for (let f = 0; f < inp.nMels; f++) {
      let x = 0, y = 0;
      for (let j = 0; j < w; j++) {
        x += spec[b - 1 - j][f];
        y += spec[b + j][f];
      }
      s += Math.abs(x - y) / w;
    }
    return s / inp.nMels;
  };
  const mean = (a: number, b: number) => {
    let s = 0, n = 0;
    for (let i = Math.max(0, a); i < Math.min(nb, b); i++, n++) s += energy[i];
    return n ? s / n : 0;
  };
  const changes: number[] = [];
  for (let b = 0; b < nb; b++) changes.push(change(b, 4) + 0.5 * change(b, 2));
  const cs = [...changes].sort((x, y) => x - y);
  const scale = cs[Math.floor(cs.length * 0.9)] || 1;
  let best = -Infinity, bestB = -1;
  for (let b = sb + 1; b < nb; b++) {
    const len = bars[b] - start;
    if (len < minLen || len > maxLen) continue;
    const k = b - sb;
    const phrase = k % 8 === 0 ? 0.5 : k % 4 === 0 ? 0.25 : 0;
    const drop = Math.max(0, mean(b - 8, b) - mean(b, b + 4));
    const score = changes[b] / scale + phrase + 2 * drop + 0.15 * (len / maxLen);
    if (score > best) {
      best = score;
      bestB = b;
    }
  }
  if (bestB < 0) {
    bestB = sb + 1;
    while (bestB + 1 < bars.length && bars[bestB + 1] - start <= maxLen) bestB++;
  }
  // the note stream stops at the section line; the music rings out over one bar
  return { start, end: bars[bestB], fade: Math.min(bar, 2.5) };
}

/** Cut [start, end + fade] out of mono samples with a short fade-in and the fade-out. */
export function cutAudio(y: Float32Array, sr: number, t: Trim): Float32Array {
  const a = Math.max(0, Math.round(t.start * sr));
  const b = Math.min(y.length, Math.round((t.end + t.fade) * sr));
  const out = y.slice(a, b);
  const fin = Math.min(out.length, Math.round(0.01 * sr));
  for (let i = 0; i < fin; i++) out[i] *= i / fin;
  if (t.fade > 0) {
    const f0 = Math.round((t.end - t.start) * sr);
    for (let i = f0; i < out.length; i++) {
      const x = (i - f0) / Math.max(1, out.length - f0);
      out[i] *= (1 - x) * (1 - x);
    }
  }
  return out;
}
