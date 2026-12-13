/** Chart generation with the exported SlotNet (encoder.onnx + context.onnx) on onnxruntime-web. */

import type * as Ort from "onnxruntime-web";
import { decodeSong, N_TYPES } from "./decode.ts";
import { measureIds, type Grid } from "./grid.ts";
import { beatTokens } from "./meta.ts";
import { postProcess, type Targets } from "./post.ts";

export interface ModelMeta {
  sr: number;
  hop: number;
  n_fft: number;
  n_mels: number;
  fps: number;
  ticks_per_beat: number;
  max_level: number;
  ctx_frames: number;
  window: number;
  stride: number;
  d_model: number;
  pool_radius: number;
  mask: number;
  courses: string[];
  levels: Record<string, { default: number; min: number; max: number }>;
  style_names: string[];
  style_table: Record<string, number[]>;
  targets: Record<string, Targets>;
  ckpt_step?: number;
  genres: string[];
  meta_courses: string[];
  ref_none: number;
  gogo_unk: number;
}

export interface SongMeta {
  /** per beat */
  gogo: Float32Array;
  demo: Float32Array;
  genre: Float32Array;
  /** [meta_courses, 10] */
  level: Float32Array;
  ura: number;
  beatTicks: number[];
}

export type Progress = (stage: string, f: number) => void;

const i64 = (ort: typeof Ort, a: ArrayLike<number>, dims: number[]) => new ort.Tensor("int64", BigInt64Array.from(Array.from(a, (v) => BigInt(v))), dims);

export class Engine {
  readonly ort: typeof Ort;
  readonly meta: ModelMeta;
  readonly backend: string;
  private enc: Ort.InferenceSession;
  private ctx: Ort.InferenceSession;
  private metaNet: Ort.InferenceSession;

  constructor(ort: typeof Ort, meta: ModelMeta, enc: Ort.InferenceSession, ctx: Ort.InferenceSession, metaNet: Ort.InferenceSession, backend: string) {
    this.ort = ort;
    this.meta = meta;
    this.enc = enc;
    this.ctx = ctx;
    this.metaNet = metaNet;
    this.backend = backend;
  }

  /** Gogo, demo start, genre, star levels and Ura for the song on this grid (meta.onnx). */
  async songMeta(feats: Float32Array, mel: Float32Array, grid: Grid): Promise<SongMeta> {
    const { d_model: D, n_mels: M } = this.meta;
    const tk = beatTokens(feats, D, mel, M, grid);
    const B = tk.B;
    const out = await this.metaNet.run({
      x: new this.ort.Tensor("float32", tk.x, [1, B, tk.W]),
      beat: i64(this.ort, tk.beat, [1, B]),
      log_bpm: new this.ort.Tensor("float32", Float32Array.from(tk.ticks, (i) => Math.log(Math.max(grid.bpms[i], 1) / 120)), [1, B]),
      mask: new this.ort.Tensor("bool", new Uint8Array(B).fill(1), [1, B]),
    });
    const sig = (a: Float32Array) => a.map((v) => 1 / (1 + Math.exp(-v)));
    const r: SongMeta = {
      gogo: sig((out.gogo.data as Float32Array).slice()),
      demo: (out.demo.data as Float32Array).slice(),
      genre: (out.genre.data as Float32Array).slice(),
      level: (out.level.data as Float32Array).slice(),
      ura: (out.ura.data as Float32Array)[0],
      beatTicks: tk.ticks,
    };
    for (const k of Object.keys(out)) out[k].dispose?.();
    return r;
  }

  /** Frame features [T, D] for the whole song: chunks with ctx_frames overlap (exact, the encoder's
   * receptive field is +-21 frames). */
  async encode(mel: Float32Array, onProgress?: Progress, chunk = 1500): Promise<Float32Array> {
    const { n_mels: M, d_model: D, ctx_frames: C } = this.meta;
    const T = mel.length / M;
    const feats = new Float32Array(T * D);
    for (let a = 0; a < T; a += chunk) {
      const b = Math.min(T, a + chunk);
      const lo = Math.max(0, a - C), hi = Math.min(T, b + C);
      const x = new this.ort.Tensor("float32", mel.slice(lo * M, hi * M), [1, hi - lo, M]);
      const out = await this.enc.run({ mel: x });
      const f = out.feats.data as Float32Array;
      feats.set(f.subarray((a - lo) * D, (b - lo) * D), a * D);
      out.feats.dispose?.();
      onProgress?.("encode", b / T);
    }
    return feats;
  }

  styleKey(course: string, level: number): number[] | null {
    return this.meta.style_table[`${course}:${level}`] ?? this.meta.style_table[course] ?? null;
  }

  targetsFor(course: string, level: number): Targets {
    return this.meta.targets[`${course}:${level}`] ?? this.meta.targets[course];
  }

  /** Context-graph runner over ticks [s0, s1) for one course on one grid. */
  runner(feats: Float32Array, grid: Grid, course: string, level: number, ref: Int8Array | null = null, gogo: Uint8Array | null = null) {
    const { d_model: D, pool_radius: R } = this.meta;
    const T = feats.length / D;
    const N = grid.n;
    // max-pool frame features around each tick
    const G = new Float32Array(N * D);
    for (let i = 0; i < N; i++) {
      const o = i * D;
      G.fill(-Infinity, o, o + D);
      for (let d = -R; d <= R; d++) {
        const f = Math.min(Math.max(grid.frames[i] + d, 0), T - 1) * D;
        for (let k = 0; k < D; k++) if (feats[f + k] > G[o + k]) G[o + k] = feats[f + k];
      }
    }
    const ci = this.meta.courses.indexOf(course);
    const lv = Math.min(Math.max(level, 0), this.meta.max_level);
    const style = this.styleKey(course, lv);
    const logBpm = Float32Array.from(grid.bpms, (b) => Math.log(Math.max(b, 1) / 120));
    const nStyle = this.meta.style_names.length;
    const refIn = new Int32Array(N).fill(this.meta.ref_none);
    if (ref) for (let i = 0; i < N; i++) refIn[i] = Math.max(0, ref[i]);
    const gogoIn = new Int32Array(N).fill(this.meta.gogo_unk);
    if (gogo) for (let i = 0; i < N; i++) gogoIn[i] = gogo[i] ? 1 : 0;
    return async (s0: number, s1: number, labelIn: Int32Array) => {
      const S = s1 - s0;
      const feeds: Record<string, Ort.Tensor> = {
        g: new this.ort.Tensor("float32", G.slice(s0 * D, s1 * D), [1, S, D]),
        pos: i64(this.ort, grid.pos.subarray(s0, s1), [1, S]),
        beat: i64(this.ort, grid.beat.subarray(s0, s1), [1, S]),
        log_bpm: new this.ort.Tensor("float32", logBpm.slice(s0, s1), [1, S]),
        course: i64(this.ort, [ci], [1]),
        level: i64(this.ort, [lv], [1]),
        style: new this.ort.Tensor("float32", Float32Array.from(style ?? new Array(nStyle).fill(0)), [1, nStyle]),
        style_known: new this.ort.Tensor("bool", Uint8Array.from([style ? 1 : 0]), [1]),
        label_in: i64(this.ort, labelIn, [1, S]),
        ref: i64(this.ort, refIn.subarray(s0, s1), [1, S]),
        gogo: i64(this.ort, gogoIn.subarray(s0, s1), [1, S]),
      };
      const out = await this.ctx.run(feeds);
      const r = { presence: (out.presence.data as Float32Array).slice(), pType: (out.p_type.data as Float32Array).slice() };
      out.presence.dispose?.();
      out.p_type.dispose?.();
      return r;
    };
  }

  async generate(feats: Float32Array, mel: Float32Array, grid: Grid, course: string, level: number,
    opt: { seed?: number; raw?: boolean; onProgress?: Progress; ref?: Int8Array | null; gogo?: Uint8Array | null } = {}): Promise<{ labels: Int8Array; raw: Int8Array }> {
    const { n_mels: M } = this.meta;
    const N = grid.n;
    const lv = Math.min(Math.max(level, 0), this.meta.max_level);
    const style = this.styleKey(course, lv);
    const run = this.runner(feats, grid, course, level, opt.ref ?? null, opt.gogo ?? null);
    const forced = new Uint8Array(N);
    for (let i = 0; i < N; i++) forced[i] = grid.valid[i] ? 0 : 1;
    const dec = await decodeSong(N, grid.pos, forced, run, {
      window: this.meta.window, stride: this.meta.stride, seed: opt.seed ?? 0,
      onProgress: (f) => opt.onProgress?.("decode", f),
    });
    if (opt.raw) return { labels: dec.labels, raw: dec.labels };
    const feat = new Float32Array(N * M);
    for (let i = 0; i < N; i++) feat.set(mel.subarray(grid.frames[i] * M, (grid.frames[i] + 1) * M), i * M);
    const ka = style ? style[this.meta.style_names.indexOf("ka_share")] : null;
    const labels = postProcess(dec.labels, dec.pEv, dec.pTy, measureIds(grid), feat, M, ka, this.targetsFor(course, lv));
    return { labels, raw: dec.labels };
  }
}

export { N_TYPES };
