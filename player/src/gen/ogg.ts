// Ogg Vorbis export through the WASM build of the reference encoder (wasm-media-encoders, MIT); loaded on first use.

export async function encodeOgg(chans: Float32Array[], sampleRate: number, onProgress?: (f: number) => void): Promise<Blob> {
  const { createOggEncoder } = await import("wasm-media-encoders");
  const enc = await createOggEncoder();
  enc.configure({ channels: chans.length as 1 | 2, sampleRate, vbrQuality: 6 }); // ~190 kbit/s for stereo 44.1 kHz
  const out: Uint8Array<ArrayBuffer>[] = [];
  // the returned bytes belong to the encoder and must be copied
  const keep = (d: Uint8Array) => d.length && out.push(d.slice());
  const n = chans[0].length;
  const step = sampleRate * 4;
  for (let i = 0; i < n; i += step) {
    keep(enc.encode(chans.map((c) => c.subarray(i, Math.min(n, i + step)))));
    onProgress?.(Math.min(1, (i + step) / n));
    await new Promise((r) => setTimeout(r, 0)); // let the page breathe
  }
  keep(enc.finalize());
  return new Blob(out, { type: "audio/ogg" });
}
