/** Log-mel exactly as training (slotnet/data.py log_mel): librosa STFT (n_fft 1024, hop 220,
 * centred, zero padding, periodic Hann), power mel with librosa's Slaney filterbank (mel_fb.bin),
 * power_to_db(ref=max, top_db=80), then (db + 40) / 40. Output row-major [T, nMels]. */

function fftRadix2(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = t;
      }
    }
  }
}

export interface MelParams {
  nFft: number;
  hop: number;
  nMels: number;
  /** [nMels, nFft/2+1] row-major */
  fb: Float32Array;
}

export function logMel(y: Float32Array, p: MelParams, onProgress?: (f: number) => void): Float32Array {
  const { nFft, hop, nMels, fb } = p;
  const nBins = nFft / 2 + 1;
  const pad = nFft / 2;
  const T = 1 + Math.floor(y.length / hop);
  const win = new Float64Array(nFft);
  for (let i = 0; i < nFft; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft);
  const mel = new Float32Array(T * nMels);
  const re = new Float64Array(nFft), im = new Float64Array(nFft), pw = new Float64Array(nBins);
  // sparse filterbank rows
  const rows: { lo: number; w: Float32Array }[] = [];
  for (let m = 0; m < nMels; m++) {
    const r = fb.subarray(m * nBins, (m + 1) * nBins);
    let lo = 0, hi = nBins - 1;
    while (lo < nBins && r[lo] === 0) lo++;
    while (hi > lo && r[hi] === 0) hi--;
    rows.push({ lo, w: r.slice(lo, hi + 1) });
  }
  let maxP = 1e-10;
  for (let t = 0; t < T; t++) {
    const s0 = t * hop - pad;
    for (let i = 0; i < nFft; i++) {
      const k = s0 + i;
      re[i] = k >= 0 && k < y.length ? y[k] * win[i] : 0;
      im[i] = 0;
    }
    fftRadix2(re, im);
    for (let k = 0; k < nBins; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
    for (let m = 0; m < nMels; m++) {
      const { lo, w } = rows[m];
      let s = 0;
      for (let j = 0; j < w.length; j++) s += w[j] * pw[lo + j];
      mel[t * nMels + m] = s;
      if (s > maxP) maxP = s;
    }
    if (onProgress && t % 2000 === 0) onProgress(t / T);
  }
  const ref = 10 * Math.log10(maxP);
  for (let i = 0; i < mel.length; i++) {
    const db = Math.max(10 * Math.log10(Math.max(1e-10, mel[i])) - ref, -80);
    mel[i] = (db + 40) / 40;
  }
  return mel;
}
