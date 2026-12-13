/** Tick grid on a constant-tempo 4/4 track: 12 ticks per beat, 48 per measure. */

export const TPB = 12;
export const BEATS_PER_BAR = 4;
export const TICKS_PER_BAR = TPB * BEATS_PER_BAR;

export interface Grid {
  n: number;
  bpm: number;
  /** time (s) of tick 0 = the first measure; may be < 0 when a pickup measure was prepended */
  start: number;
  times: Float64Array;
  frames: Int32Array;
  pos: Int32Array;
  beat: Int32Array;
  /** tick lies inside the audio */
  valid: Uint8Array;
  /** BPM of each measure (TJA #BPMCHANGE at every change); constant grids: all equal to bpm */
  barBpm: Float64Array;
  /** BPM at each tick (its measure's) */
  bpms: Float32Array;
}

/** Measures from the first downbeat (t0) to the end of the audio; a measure before t0 is added
 * when there is at least a beat of audio before it (pickup notes). */
export function buildGrid(bpm: number, t0: number, duration: number, fps: number, nFrames: number): Grid {
  const beat = 60 / bpm;
  const bar = BEATS_PER_BAR * beat;
  let start = t0;
  while (start - bar > -beat && start >= beat) start -= bar;
  const nBars = Math.max(1, Math.floor((duration - start) / bar));
  const n = nBars * TICKS_PER_BAR;
  const g: Grid = {
    n, bpm, start,
    times: new Float64Array(n), frames: new Int32Array(n), pos: new Int32Array(n), beat: new Int32Array(n), valid: new Uint8Array(n),
    barBpm: new Float64Array(nBars).fill(bpm), bpms: new Float32Array(n).fill(bpm),
  };
  for (let i = 0; i < n; i++) {
    const t = start + (i / TPB) * beat;
    g.times[i] = t;
    const f = Math.round(t * fps);
    g.valid[i] = f >= 0 && f < nFrames ? 1 : 0;
    g.frames[i] = Math.min(Math.max(f, 0), nFrames - 1);
    g.pos[i] = i % TPB;
    g.beat[i] = Math.floor(i / TPB) % BEATS_PER_BAR;
  }
  return g;
}

export function measureIds(g: Grid): Int32Array {
  const m = new Int32Array(g.n);
  for (let i = 0; i < g.n; i++) m[i] = Math.floor(i / TICKS_PER_BAR);
  return m;
}

/** Measures on tracked beats (tempo drift): every 4 beats from the downbeat index `down` make a
 * measure, its BPM rounded to 0.001 as the TJA will store it; ticks are spaced evenly inside each
 * measure and the measure starts are accumulated from the rounded BPMs, so the grid matches the
 * TJA exactly. Same pickup rule as buildGrid. `beats` must cover the whole audio. */
export function buildGridFromBeats(beats: ArrayLike<number>, down: number, duration: number, fps: number, nFrames: number): Grid {
  const B = beats.length;
  // beat index (fractional) → time
  const at = (x: number) => {
    const i = Math.min(Math.max(Math.floor(x), 0), B - 2);
    return beats[i] + (x - i) * (beats[i + 1] - beats[i]);
  };
  let k = ((down % 4) + 4) % 4;
  while (k + 4 < B && at(k) < 0) k += 4; // first downbeat at or after 0
  // measures before it while there is at least a beat of audio before the downbeat
  while (k >= 4 && at(k) >= at(k) - at(k - 1) && at(k - 4) > -(at(k) - at(k - 1))) k -= 4;
  const start = at(k);
  const bars: number[] = [];
  let t = start;
  for (let j = k; j + 4 < B && t < duration; j += 4) {
    const bpm = Math.round((240 / (at(j + 4) - at(j))) * 1000) / 1000;
    if (t + 240 / bpm > duration + 1e-6) break;
    bars.push(bpm);
    t += 240 / bpm;
  }
  if (!bars.length) bars.push(Math.round((240 / (at(k + 4) - at(k))) * 1000) / 1000);
  const nBars = bars.length;
  const n = nBars * TICKS_PER_BAR;
  const sorted = [...bars].sort((a, b) => a - b);
  const g: Grid = {
    n, bpm: sorted[sorted.length >> 1], start,
    times: new Float64Array(n), frames: new Int32Array(n), pos: new Int32Array(n), beat: new Int32Array(n), valid: new Uint8Array(n),
    barBpm: Float64Array.from(bars), bpms: new Float32Array(n),
  };
  let b0 = start;
  for (let m = 0; m < nBars; m++) {
    const len = 240 / bars[m];
    for (let j = 0; j < TICKS_PER_BAR; j++) {
      const i = m * TICKS_PER_BAR + j;
      const tt = b0 + (j / TICKS_PER_BAR) * len;
      g.times[i] = tt;
      const f = Math.round(tt * fps);
      g.valid[i] = f >= 0 && f < nFrames ? 1 : 0;
      g.frames[i] = Math.min(Math.max(f, 0), nFrames - 1);
      g.pos[i] = i % TPB;
      g.beat[i] = Math.floor(i / TPB) % BEATS_PER_BAR;
      g.bpms[i] = bars[m];
    }
    b0 += len;
  }
  return g;
}
