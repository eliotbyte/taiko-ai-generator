/** Iterative (MaskGIT) decoding, a port of slotnet/evaluate.py decode_song with hybrid=True,
 * calibrate=True, calib="group" (what generate.py uses). */

export const MASK = 10;
export const N_TYPES = 9;
const POS_GROUP = [0, 4, 4, 2, 3, 4, 1, 4, 3, 2, 4, 4];

export interface ContextOut {
  /** presence logits [S] */
  presence: Float32Array;
  /** type probabilities [S, 9] (class - 1) */
  pType: Float32Array;
}

/** Runs the context graph on ticks [s0, s1) with the given label_in. */
export type ContextFn = (s0: number, s1: number, labelIn: Int32Array) => Promise<ContextOut>;

export interface Decoded {
  labels: Int8Array;
  pEv: Float32Array;
  pTy: Float32Array;
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function densityBias(p: number[]): number {
  const k = Math.round(p.reduce((a, b) => a + b, 0));
  if (k <= 0) return 0;
  const lg = p.map((v) => {
    const c = Math.min(Math.max(v, 1e-6), 1 - 1e-6);
    return Math.log(c / (1 - c));
  }).sort((a, b) => b - a);
  return -lg[Math.min(k, lg.length) - 1] + 1e-4;
}

/** Stable sort of indices by descending score. */
function argsortDesc(idx: number[], score: (i: number) => number): number[] {
  return idx.map((i, o) => [i, o, score(i)] as const).sort((a, b) => b[2] - a[2] || a[1] - b[1]).map((x) => x[0]);
}

export async function decodeSong(
  n: number, pos: Int32Array, forcedRest: Uint8Array, run: ContextFn,
  opt: { window?: number; stride?: number; nIter?: number; seed?: number; onProgress?: (f: number) => void } = {},
): Promise<Decoded> {
  const W = opt.window ?? 768, stride = opt.stride ?? 384, nIter = opt.nIter ?? 8;
  const rng = mulberry32(opt.seed ?? 0);
  const dec = new Int32Array(n).fill(-1);
  const pEv = new Float32Array(n);
  const pTy = new Float32Array(n * N_TYPES);
  let s0 = 0;
  while (s0 < n) {
    const s1 = Math.min(n, s0 + W);
    const keepTo = s1 >= n ? n : s0 + stride;
    const S = s1 - s0;
    const known = dec.slice(s0, s1);
    const labelIn = () => {
      const li = new Int32Array(S);
      for (let i = 0; i < S; i++) li[i] = known[i] >= 0 && !forcedRest[s0 + i] ? known[i] : MASK;
      return li;
    };
    for (let i = 0; i < S; i++) if (forcedRest[s0 + i]) known[i] = 0;
    let todo: number[] = [];
    for (let i = 0; i < S; i++) if (known[i] < 0) todo.push(i);
    // where: one calibrated pass, undecided ticks masked; rests become known input
    let out = await run(s0, s1, labelIn());
    const pRaw = Array.from(out.presence, sigmoid);
    const bias = todo.length ? densityBias(todo.map((i) => pRaw[i])) : 0;
    const keep = new Uint8Array(S);
    const groups = new Map<number, number[]>();
    for (const i of todo) {
      const gv = POS_GROUP[pos[s0 + i]];
      if (!groups.has(gv)) groups.set(gv, []);
      groups.get(gv)!.push(i);
    }
    for (const gv of [...groups.keys()].sort((a, b) => a - b)) {
      const ix = groups.get(gv)!;
      const k = Math.floor(ix.reduce((a, i) => a + pRaw[i], 0) + rng());
      for (const i of argsortDesc(ix, (i) => pRaw[i]).slice(0, k)) keep[i] = 1;
    }
    const next: number[] = [];
    for (const i of todo) {
      const pe0 = keep[i] ? Math.max(pRaw[i], 0.5 + 1e-6) : Math.min(pRaw[i], 0.5);
      if (pe0 <= 0.5) {
        known[i] = 0;
        pEv[s0 + i] = pe0;
        pTy.set(out.pType.subarray(i * N_TYPES, (i + 1) * N_TYPES), (s0 + i) * N_TYPES);
      } else next.push(i);
    }
    todo = next;
    const total = todo.length;
    // what: event ticks only, most confident type first, cosine schedule
    for (let it = 0; it < nIter && todo.length; it++) {
      out = await run(s0, s1, labelIn());
      const choice = new Int32Array(S), conf = new Float64Array(S);
      for (const i of todo) {
        let bj = 0, bv = -Infinity;
        for (let j = 0; j < N_TYPES; j++) {
          const v = Math.log(Math.max(out.pType[i * N_TYPES + j], 1e-9));
          if (v > bv) { bv = v; bj = j; }
        }
        choice[i] = bj + 1;
        conf[i] = bv;
      }
      const remainAfter = Math.floor(total * Math.cos((Math.PI / 2) * (it + 1) / nIter));
      const nCommit = it < nIter - 1 ? todo.length - remainAfter : todo.length;
      const order = argsortDesc(todo, (i) => conf[i]);
      for (const i of order.slice(0, nCommit)) {
        known[i] = choice[i];
        pEv[s0 + i] = sigmoid(out.presence[i] + bias);
        pTy.set(out.pType.subarray(i * N_TYPES, (i + 1) * N_TYPES), (s0 + i) * N_TYPES);
      }
      todo = order.slice(nCommit);
    }
    for (let i = 0; i < keepTo - s0; i++) dec[s0 + i] = known[i];
    s0 = keepTo;
    opt.onProgress?.(s0 / n);
  }
  const labels = new Int8Array(n);
  for (let i = 0; i < n; i++) labels[i] = forcedRest[i] ? 0 : Math.max(0, dec[i]);
  return { labels, pEv, pTy };
}
