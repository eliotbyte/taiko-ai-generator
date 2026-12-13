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
