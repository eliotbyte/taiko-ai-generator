/// <reference lib="webworker" />
/** Runs the whole generator off the main thread: mel, tempo, trim, model, post-processing, TJA. */

import * as ort from "onnxruntime-web/webgpu";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";
// the glue as a separate file: WASM threads start workers from its URL (inside this bundled
// worker, the embedded copy would point them back at this file)
import mjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url";
import { Engine, type ModelMeta } from "./engine.ts";
import { buildGrid, buildGridFromBeats, type Grid } from "./grid.ts";
import { logMel } from "./mel.ts";
import { estimateTempo, trackBeats, type BeatTrack, type Tempo } from "./tempo.ts";
import { demoStart, gogoTicks, pickLevels } from "./meta.ts";
import { toTja, type SongHeader } from "./tja.ts";
import { autoTrim, barLines, cutAudio, type Trim } from "./trim.ts";

export type WorkerIn =
  | { type: "init"; base: string; backend?: string | null }
  | { type: "analyze"; y: Float32Array; maxLen: number }
  /** the whole song: metadata, then every course hardest first, each given the one above it */
  | { type: "song"; trim: Trim; bpm: number; shift: number; pinned: Record<string, number>; ura: boolean | null }
  /** one course at a new level, and the easier courses that hang off it */
  | { type: "regen"; course: string; level: number; levels?: Record<string, number> }
  | { type: "ura"; on: boolean; level: number | null }
  | { type: "export"; head: SongHeader };

export interface MetaInfo {
  genre: string;
  genreProbs: Record<string, number>;
  levels: Record<string, number>;
  ura: number;
  demoStart: number;
  gogoShare: number;
}

export type WorkerOut =
  | { type: "ready"; backend: string; meta: Pick<ModelMeta, "courses" | "levels" | "ckpt_step" | "genres"> }
  | { type: "analyzed"; tempo: Tempo; /** median BPM when the tempo drifts and beats are tracked */ varying: number | null; /** BPM per section when the tempo changes */ sections: number[] | null; duration: number; trim: Trim; bars: number[]; overview: Float32Array }
  | { type: "progress"; stage: string; f: number }
  | { type: "meta"; info: MetaInfo }
  | { type: "chart"; course: string; level: number; notes: number; ms: number; tja: string; pending: string[] }
  | { type: "done"; ms: number }
  | { type: "export"; tja: string }
  | { type: "error"; message: string };

const post = (m: WorkerOut, tr?: Transferable[]) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, tr ?? []);

let engine: Engine | null = null;
let fb: Float32Array;
let song: { y: Float32Array; tempo: Tempo; track: BeatTrack; mel: Float32Array } | null = null;
// per trim: cut mel and frame features
let cut: { key: string; mel: Float32Array; feats: Float32Array } | null = null;
/** the song being generated: grid on the cut, metadata, charts per course */
let cur: {
  grid: Grid; gogo: Uint8Array; demo: number; genre: string;
  charts: Map<string, { level: number; labels: Int8Array }>;
} | null = null;
let job = 0;
/** easier course → the course it is generated from */
const HIGHER: Record<string, string> = { Easy: "Normal", Normal: "Hard", Hard: "Oni" };
const LOWER: Record<string, string> = { Oni: "Hard", Hard: "Normal", Normal: "Easy" };

const files = new Map<string, Uint8Array>();
/** A file of the model, read as it streams in; onBytes gets the bytes so far and the expected size
 * (Content-Length, or the bytes so far when the body arrives compressed and is larger). */
async function bytes(url: string, onBytes?: (got: number, total: number) => void): Promise<Uint8Array> {
  if (!files.has(url)) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} ${url}`);
    const total = Number(r.headers.get("content-length")) || 0;
    onBytes?.(0, total);
    if (!r.body || !onBytes) {
      files.set(url, new Uint8Array(await r.arrayBuffer()));
    } else {
      const reader = r.body.getReader();
      const parts: Uint8Array[] = [];
      let n = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        n += value.length;
        onBytes(n, Math.max(total, n));
      }
      const out = new Uint8Array(n);
      let o = 0;
      for (const part of parts) {
        out.set(part, o);
        o += part.length;
      }
      files.set(url, out);
    }
  }
  return files.get(url)!;
}

/** Downloads the files of the first backend to try all at once, posting the share done ("model" stage),
 * then "start" while the sessions are created. */
async function download(urls: string[]) {
  const got = new Map<string, number>(), total = new Map<string, number>();
  let last = 0;
  const report = (force = false) => {
    const now = performance.now();
    if (!force && now - last < 50) return;
    last = now;
    let a = 0, b = 0;
    for (const u of urls) {
      a += got.get(u) ?? 0;
      b += total.get(u) ?? 0;
    }
    // the share only means something once every file has said how big it is
    post({ type: "progress", stage: "model", f: total.size === urls.length && b > 0 ? Math.min(1, a / b) : 0 });
  };
  await Promise.all(urls.map((u) => bytes(u, (n, t) => {
    got.set(u, n);
    total.set(u, t);
    report();
  })));
  report(true);
  post({ type: "progress", stage: "start", f: 1 });
}

async function init(base: string, prefer?: string | null) {
  ort.env.wasm.wasmPaths = { wasm: wasmUrl, mjs: mjsUrl };
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
  const meta: ModelMeta = await fetch(base + "model.json").then((r) => r.json());
  const fbBuf: ArrayBuffer = await (await fetch(base + "mel_fb.bin")).arrayBuffer();
  fb = new Float32Array(fbBuf);
  const gpu = prefer !== "wasm" && "gpu" in navigator && (await (navigator as Navigator & { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter().catch(() => null));
  const tries: [string, string, string[]][] = gpu
    ? [["webgpu", "context.onnx", ["webgpu", "wasm"]], ["wasm", "context.int8.onnx", ["wasm"]]]
    : [["wasm", "context.int8.onnx", ["wasm"]]];
  await download(["encoder.onnx", tries[0][1], "meta.onnx"].map((f) => base + f));
  let lastErr: unknown = null;
  for (const [name, ctxFile, eps] of tries) {
    try {
      const opts = { executionProviders: eps, graphOptimizationLevel: "all" } as ort.InferenceSession.SessionOptions;
      // one at a time: the WebGPU EP refuses to create two sessions at once
      const enc = await ort.InferenceSession.create(await bytes(base + "encoder.onnx"), opts);
      const ctx = await ort.InferenceSession.create(await bytes(base + ctxFile), opts);
      const mn = await ort.InferenceSession.create(await bytes(base + "meta.onnx"), opts);
      engine = new Engine(ort, meta, enc, ctx, mn, name);
      post({ type: "ready", backend: name + (name === "wasm" ? ` ×${ort.env.wasm.numThreads}` : ""),
        meta: { courses: meta.courses, levels: meta.levels, ckpt_step: meta.ckpt_step, genres: meta.genres } });
      return;
    } catch (e) {
      console.warn(`[gen] ${name} backend failed:`, e);
      lastErr = e;
    }
  }
  throw lastErr;
}

function melOf(y: Float32Array, stage: string) {
  const m = engine!.meta;
  return logMel(y, { nFft: m.n_fft, hop: m.hop, nMels: m.n_mels, fb }, (f) => post({ type: "progress", stage, f }));
}

function analyze(y: Float32Array, maxLen: number) {
  const m = engine!.meta;
  const mel = melOf(y, "analyze");
  const tempo = estimateTempo(mel, m.n_mels, m.fps, { latency: 0.007 });
  const track = trackBeats(mel, m.n_mels, m.fps, tempo, { latency: 0.007 });
  song = { y, tempo, track, mel };
  cut = null;
  const duration = y.length / m.sr;
  const inp = { mel, nMels: m.n_mels, fps: m.fps, duration, bpm: tempo.bpm, t0: tempo.t0 };
  const trim = autoTrim(inp, { maxLen });
  // loudness overview, ~4 points per second
  const T = mel.length / m.n_mels, step = Math.max(1, Math.round(m.fps / 4));
  const overview = new Float32Array(Math.ceil(T / step));
  for (let i = 0; i < overview.length; i++) {
    let s = 0, n = 0;
    for (let t = i * step; t < Math.min(T, (i + 1) * step); t++, n++) for (let f = 0; f < m.n_mels; f++) s += mel[t * m.n_mels + f];
    overview[i] = s / Math.max(1, n * m.n_mels);
  }
  post({ type: "analyzed", tempo, varying: track.varying ? track.bpm : null, sections: track.sections ?? null, duration, trim, bars: barLines(inp), overview });
}

/** The cut, its mel and frame features, computed once per trim. */
async function prepare(trim: Trim) {
  const key = `${trim.start}:${trim.end}:${trim.fade}`;
  if (cut?.key === key) return cut;
  const m = engine!.meta;
  const y = cutAudio(song!.y, m.sr, trim);
  const mel = melOf(y, "mel");
  const feats = await engine!.encode(mel, (s, f) => post({ type: "progress", stage: s, f }));
  cut = { key, mel, feats };
  return cut;
}

/** Grid on the cut: detected (or user) BPM, detected downbeat moved by `shift` beats. Model-scored
 * phase hypotheses were tried and picked worse than the detector (phase 54% vs 89% on 37 songs). */
function gridFor(trim: Trim, bpm: number, shift: number, nFrames: number): Grid {
  const m = engine!.meta;
  const tr = song!.track;
  // tracked beats (tempo drift) unless the user typed another BPM
  if (tr.varying && Math.abs(bpm - Math.round(tr.bpm * 100) / 100) < 0.005) {
    const B = tr.beats.length;
    const beats = new Float64Array(B);
    for (let k = 0; k < B; k++) {
      // shift by a fraction of a beat: interpolate between neighbouring beats
      const x = Math.min(k + shift, B - 1.000001);
      const i = Math.floor(x);
      beats[k] = tr.beats[i] + (x - i) * (tr.beats[i + 1] - tr.beats[i]) - trim.start;
    }
    return buildGridFromBeats(beats, tr.down, trim.end - trim.start, m.fps, nFrames);
  }
  const P = 60 / bpm;
  const t0 = (((song!.tempo.t0 - trim.start + shift * P) % (4 * P)) + 4 * P) % (4 * P);
  return buildGrid(bpm, t0, trim.end - trim.start, m.fps, nFrames);
}

const progress = (s: string, f: number) => post({ type: "progress", stage: s, f });
const hdr = (): SongHeader => ({ title: "untitled", wave: "song.wav", genre: cur?.genre, demoStart: cur?.demo });

function chartsTja(head: SongHeader): string {
  const c = cur!;
  const list = [...c.charts].map(([course, v]) => ({ course, level: v.level, labels: v.labels }));
  return toTja(c.grid, list, head, c.gogo);
}

/** Generates `course` (given its harder neighbour when there is one) and stores it. */
async function genCourse(course: string, level: number, my: number) {
  const t = performance.now();
  const c = cut!, g = cur!;
  const ref = HIGHER[course] ? g.charts.get(HIGHER[course])?.labels ?? null : null;
  const { labels } = await engine!.generate(c.feats, c.mel, g.grid, course, level, { seed: 0, ref, gogo: g.gogo, onProgress: progress });
  if (my !== job) return false;
  g.charts.set(course, { level, labels });
  let notes = 0;
  for (const v of labels) if (v > 0 && v < 9) notes++;
  return { notes, ms: performance.now() - t };
}

async function runCourses(list: [string, number][], my: number) {
  const t0 = performance.now();
  for (let i = 0; i < list.length; i++) {
    const [course, level] = list[i];
    const r = await genCourse(course, level, my);
    if (!r) return;
    post({ type: "chart", course, level, notes: r.notes, ms: r.ms, tja: chartsTja(hdr()), pending: list.slice(i + 1).map((x) => x[0]) });
  }
  post({ type: "done", ms: performance.now() - t0 });
}

async function songAll(msg: Extract<WorkerIn, { type: "song" }>) {
  const my = ++job;
  const m = engine!.meta;
  const c = await prepare(msg.trim);
  if (my !== job) return;
  const grid = gridFor(msg.trim, msg.bpm, msg.shift, c.mel.length / m.n_mels);
  progress("meta", 0);
  const sm = await engine!.songMeta(c.feats, c.mel, grid);
  if (my !== job) return;
  const gogo = gogoTicks(sm.gogo, grid);
  let gi = 0;
  sm.genre.forEach((v, i) => v > sm.genre[gi] && (gi = i));
  const levels = { ...pickLevels(sm.level, m.meta_courses, m.max_level), ...msg.pinned };
  const demo = demoStart(sm.demo, grid);
  cur = { grid, gogo, demo, genre: m.genres[gi], charts: new Map() };
  let gs = 0;
  for (const v of gogo) gs += v;
  post({ type: "meta", info: {
    genre: m.genres[gi], genreProbs: Object.fromEntries(m.genres.map((g, i) => [g, sm.genre[i]])),
    levels, ura: sm.ura, demoStart: demo, gogoShare: gs / Math.max(1, grid.n),
  } });
  const withUra = msg.ura ?? sm.ura > 0.5;
  const order = ["Oni", "Hard", "Normal", "Easy", ...(withUra ? ["Edit"] : [])];
  await runCourses(order.map((k) => [k, levels[k]]), my);
}

async function regen(msg: Extract<WorkerIn, { type: "regen" }>) {
  if (!cur) return;
  const my = ++job;
  const list: [string, number][] = [[msg.course, msg.level]];
  for (let k = LOWER[msg.course]; k; k = LOWER[k]) {
    const have = cur.charts.get(k);
    if (have) list.push([k, msg.levels?.[k] ?? have.level]);
  }
  await runCourses(list, my);
}

async function ura(msg: Extract<WorkerIn, { type: "ura" }>) {
  if (!cur) return;
  if (!msg.on) {
    cur.charts.delete("Edit");
    post({ type: "chart", course: "Edit", level: 0, notes: 0, ms: 0, tja: chartsTja(hdr()), pending: [] });
    post({ type: "done", ms: 0 });
    return;
  }
  const oni = cur.charts.get("Oni")?.level ?? 9;
  await runCourses([["Edit", msg.level ?? Math.min(10, oni + 1)]], ++job);
}

// one message at a time: a new song / regen waits for the previous step, and supersedes it (job)
let queue: Promise<void> = Promise.resolve();

self.onmessage = async (ev: MessageEvent<WorkerIn>) => {
  try {
    const m = ev.data;
    if (m.type === "init") await init(m.base, m.backend);
    else if (m.type === "analyze") {
      job++;
      analyze(m.y, m.maxLen);
    } else if (m.type === "export") post({ type: "export", tja: cur ? chartsTja({ ...m.head, genre: m.head.genre ?? cur.genre, demoStart: cur.demo }) : "" });
    else {
      if (m.type === "song" || m.type === "regen") job++; // stop what is running at its next course
      const step = m.type === "song" ? () => songAll(m) : m.type === "regen" ? () => regen(m) : () => ura(m);
      queue = queue.then(step).catch((e) => post({ type: "error", message: e instanceof Error ? e.message : String(e) }));
      await queue;
    }
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e) });
  }
};
