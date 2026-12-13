/// <reference lib="webworker" />
/** Runs the whole generator off the main thread: mel, tempo, trim, model, post-processing, TJA. */

import * as ort from "onnxruntime-web/webgpu";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";
// the glue as a separate file: WASM threads start workers from its URL (inside this bundled
// worker, the embedded copy would point them back at this file)
import mjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url";
import { Engine, type ModelMeta } from "./engine.ts";
import { buildGrid, type Grid } from "./grid.ts";
import { logMel } from "./mel.ts";
import { estimateTempo, type Tempo } from "./tempo.ts";
import { toTja } from "./tja.ts";
import { autoTrim, barLines, cutAudio, type Trim } from "./trim.ts";

export type WorkerIn =
  | { type: "init"; base: string; backend?: string | null }
  | { type: "analyze"; y: Float32Array; maxLen: number }
  | { type: "generate"; trim: Trim; course: string; level: number; bpm: number; shift: number; title: string; wave: string; seed: number };

export type WorkerOut =
  | { type: "ready"; backend: string; meta: Pick<ModelMeta, "courses" | "levels" | "ckpt_step"> }
  | { type: "analyzed"; tempo: Tempo; duration: number; trim: Trim; bars: number[]; overview: Float32Array }
  | { type: "progress"; stage: string; f: number }
  | { type: "generated"; course: string; level: number; tja: string; bpm: number; start: number; notes: number; ms: number }
  | { type: "error"; message: string };

const post = (m: WorkerOut, tr?: Transferable[]) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m, tr ?? []);

let engine: Engine | null = null;
let fb: Float32Array;
let song: { y: Float32Array; tempo: Tempo; mel: Float32Array } | null = null;
// per trim: cut mel and frame features
let cut: { key: string; mel: Float32Array; feats: Float32Array } | null = null;

const files = new Map<string, Uint8Array>();
async function bytes(url: string): Promise<Uint8Array> {
  if (!files.has(url)) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} ${url}`);
    files.set(url, new Uint8Array(await r.arrayBuffer()));
  }
  return files.get(url)!;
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
  let lastErr: unknown = null;
  for (const [name, ctxFile, eps] of tries) {
    try {
      const opts = { executionProviders: eps, graphOptimizationLevel: "all" } as ort.InferenceSession.SessionOptions;
      // one at a time: the WebGPU EP refuses to create two sessions at once
      const enc = await ort.InferenceSession.create(await bytes(base + "encoder.onnx"), opts);
      const ctx = await ort.InferenceSession.create(await bytes(base + ctxFile), opts);
      engine = new Engine(ort, meta, enc, ctx, name);
      post({ type: "ready", backend: name + (name === "wasm" ? ` ×${ort.env.wasm.numThreads}` : ""), meta: { courses: meta.courses, levels: meta.levels, ckpt_step: meta.ckpt_step } });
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
  song = { y, tempo, mel };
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
  post({ type: "analyzed", tempo, duration, trim, bars: barLines(inp), overview });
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
  const P = 60 / bpm;
  const t0 = (((song!.tempo.t0 - trim.start + shift * P) % (4 * P)) + 4 * P) % (4 * P);
  return buildGrid(bpm, t0, trim.end - trim.start, m.fps, nFrames);
}

async function generate(msg: Extract<WorkerIn, { type: "generate" }>) {
  const t = performance.now();
  const c = await prepare(msg.trim);
  const grid = gridFor(msg.trim, msg.bpm, msg.shift, c.mel.length / engine!.meta.n_mels);
  const { labels } = await engine!.generate(c.feats, c.mel, grid, msg.course, msg.level, {
    seed: msg.seed, onProgress: (s, f) => post({ type: "progress", stage: s, f }),
  });
  let notes = 0;
  for (const v of labels) if (v > 0 && v < 9) notes++;
  const tja = toTja(grid, [{ course: msg.course, level: msg.level, labels }], msg.title, msg.wave);
  post({ type: "generated", course: msg.course, level: msg.level, tja, bpm: grid.bpm, start: grid.start, notes, ms: performance.now() - t });
}

self.onmessage = async (ev: MessageEvent<WorkerIn>) => {
  try {
    const m = ev.data;
    if (m.type === "init") await init(m.base, m.backend);
    else if (m.type === "analyze") analyze(m.y, m.maxLen);
    else if (m.type === "generate") await generate(m);
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e) });
  }
};
