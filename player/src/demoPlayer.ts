import type { NoteKind, TimedNote } from "./types";
import { chartToMedia } from "./timing";

export type SfxSource = "off" | "gt" | "pred" | "both";

const LOOKAHEAD = 0.12; // s: hits are scheduled on the audio clock this far ahead
/** level of the recorded hits (they come much hotter than the synthesised ones) */
const SAMPLE_GAIN = 0.5;

/** Synthesised drum hits: a deep membrane "don" and a bright rim "ka". */
export class SfxEngine {
  private ctx: AudioContext | null = null;
  private out: GainNode | null = null;
  private noise: AudioBuffer | null = null;
  private volume = 1;
  /** recorded hits from public/sfx/ (don.wav, ka.wav) when they are there; otherwise the synthesised ones */
  private samples: { don?: AudioBuffer; ka?: AudioBuffer } = {};

  ac(): AudioContext {
    if (!this.ctx) {
      const ctx = new AudioContext({ latencyHint: "interactive" });
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -10;
      comp.ratio.value = 4;
      comp.attack.value = 0.001;
      comp.release.value = 0.08;
      this.out = ctx.createGain();
      this.out.gain.value = this.volume;
      this.out.connect(comp);
      comp.connect(ctx.destination);
      const buf = ctx.createBuffer(1, Math.floor(ctx.sampleRate * 0.3), ctx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
      this.noise = buf;
      this.ctx = ctx;
      for (const k of ["don", "ka"] as const) {
        fetch(`./sfx/${k}.wav`)
          .then((r) => (r.ok && /audio|wav|octet/.test(r.headers.get("content-type") ?? "") ? r.arrayBuffer() : Promise.reject()))
          .then((b) => ctx.decodeAudioData(b))
          .then((buf) => (this.samples[k] = buf))
          .catch(() => {});
      }
    }
    return this.ctx;
  }

  async resume() {
    const ctx = this.ac();
    if (ctx.state === "suspended") await ctx.resume();
  }

  setVolume(v: number) {
    this.volume = v;
    if (this.out) this.out.gain.value = v;
  }

  /** when: AudioContext time. */
  hit(kind: "don" | "ka", big: boolean, pan: number, when: number) {
    const ctx = this.ac();
    const t = Math.max(when, ctx.currentTime);
    const amp = big ? 1.35 : 1.0;
    const panner = ctx.createStereoPanner();
    panner.pan.value = Math.max(-1, Math.min(1, pan));
    panner.connect(this.out!);

    const sample = this.samples[kind];
    if (sample) {
      const src = ctx.createBufferSource();
      src.buffer = sample;
      const g = ctx.createGain();
      g.gain.value = SAMPLE_GAIN * (big ? 1.35 : 1);
      src.connect(g).connect(panner);
      src.start(t);
      return;
    }

    const env = (g: GainNode, peak: number, decay: number) => {
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(peak, t + 0.002);
      g.gain.exponentialRampToValueAtTime(0.0001, t + decay);
    };

    if (kind === "don") {
      // membrane: pitched sine dropping fast, plus a soft low thump of filtered noise
      const osc = ctx.createOscillator();
      osc.type = "sine";
      osc.frequency.setValueAtTime(big ? 150 : 175, t);
      osc.frequency.exponentialRampToValueAtTime(big ? 52 : 62, t + 0.14);
      const g = ctx.createGain();
      env(g, 0.95 * amp, big ? 0.42 : 0.3);
      osc.connect(g).connect(panner);
      osc.start(t);
      osc.stop(t + 0.45);

      const n = ctx.createBufferSource();
      n.buffer = this.noise;
      const lp = ctx.createBiquadFilter();
      lp.type = "lowpass";
      lp.frequency.value = 900;
      const ng = ctx.createGain();
      env(ng, 0.45 * amp, 0.06);
      n.connect(lp).connect(ng).connect(panner);
      n.start(t);
      n.stop(t + 0.08);
    } else {
      // rim: bright band-passed noise crack plus a short wooden "tok"
      const n = ctx.createBufferSource();
      n.buffer = this.noise;
      const bp = ctx.createBiquadFilter();
      bp.type = "bandpass";
      bp.frequency.value = 3200;
      bp.Q.value = 1.2;
      const ng = ctx.createGain();
      env(ng, 1.6 * amp, 0.07);
      n.connect(bp).connect(ng).connect(panner);
      n.start(t);
      n.stop(t + 0.09);

      const osc = ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(1500, t);
      osc.frequency.exponentialRampToValueAtTime(950, t + 0.05);
      const g = ctx.createGain();
      env(g, 0.8 * amp, 0.08);
      osc.connect(g).connect(panner);
      osc.start(t);
      osc.stop(t + 0.1);
    }
  }
}

function sfxOf(k: NoteKind): { kind: "don" | "ka"; big: boolean } | null {
  switch (k) {
    case "don":
    case "don_2p":
      return { kind: "don", big: false };
    case "don_big":
      return { kind: "don", big: true };
    case "ka":
    case "ka_2p":
      return { kind: "ka", big: false };
    case "ka_big":
      return { kind: "ka", big: true };
    case "roll_start":
    case "balloon_start":
      return { kind: "don", big: false };
    case "roll_big":
    case "balloon_big":
      return { kind: "don", big: true };
    default:
      return null;
  }
}

interface NoteStream {
  notes: TimedNote[];
  idx: number;
  pan: number;
}

export class DemoPlayer {
  private audio: HTMLAudioElement | null = null;
  private raf = 0;
  private gt: NoteStream = { notes: [], idx: 0, pan: -0.3 };
  private pred: NoteStream = { notes: [], idx: 0, pan: 0.3 };
  private sfxSource: SfxSource = "pred";
  private offsetSec = 0;
  private musicVolume = 0.55;
  /** where to go once the seek in flight is done (null: nowhere) */
  private pendingSeek: number | null = null;

  constructor(
    private onTick: (timeSec: number) => void,
    private onEnd: () => void,
    private sfx: SfxEngine,
  ) {}

  setSfxSource(source: SfxSource) {
    this.sfxSource = source;
  }

  setOffset(offsetSec: number) {
    this.offsetSec = offsetSec;
  }

  getOffset(): number {
    return this.offsetSec;
  }

  setMusicVolume(v: number) {
    this.musicVolume = v;
    if (this.audio) this.audio.volume = v;
  }

  get playing(): boolean {
    return !!this.audio && !this.audio.paused;
  }

  get currentTime(): number {
    return this.audio?.currentTime ?? 0;
  }

  get duration(): number {
    const d = this.audio?.duration ?? 0;
    return Number.isFinite(d) ? d : 0;
  }

  async loadAudio(url: string, onDuration?: (d: number) => void) {
    this.pause();
    this.pendingSeek = null;
    this.audio = new Audio(url);
    if (onDuration) this.audio.addEventListener("durationchange", () => onDuration(this.duration));
    this.audio.preload = "auto";
    this.audio.volume = this.musicVolume;
    await new Promise<void>((resolve, reject) => {
      this.audio!.addEventListener("canplaythrough", () => resolve(), { once: true });
      this.audio!.addEventListener("error", () => reject(new Error("failed to load audio")), { once: true });
    });
    // while the slider is dragged, only one seek runs at a time and the last position waits for it: a seek cut short
    // by the next one keeps the audio silent until the drag stops
    this.audio.addEventListener("seeked", () => {
      if (this.pendingSeek === null || !this.audio) return;
      const t = this.pendingSeek;
      this.pendingSeek = null;
      this.audio.currentTime = t;
      this.seekStreams(t);
    });
    this.audio.addEventListener("ended", () => {
      cancelAnimationFrame(this.raf);
      this.onEnd();
    });
  }

  setNoteStreams(gtNotes: TimedNote[], predNotes: TimedNote[]) {
    const sort = (n: TimedNote[]) => [...n].sort((a, b) => a.timeSec - b.timeSec);
    this.gt = { notes: sort(gtNotes), idx: 0, pan: -0.3 };
    this.pred = { notes: sort(predNotes), idx: 0, pan: 0.3 };
    this.seekStreams(this.currentTime);
  }

  private seekStreams(t: number) {
    for (const s of [this.gt, this.pred]) {
      let i = 0;
      while (i < s.notes.length && chartToMedia(s.notes[i].timeSec, this.offsetSec) < t - 0.001) i++;
      s.idx = i;
    }
  }

  private schedule(stream: NoteStream, mediaT: number, ctxNow: number) {
    while (stream.idx < stream.notes.length) {
      const n = stream.notes[stream.idx];
      const at = chartToMedia(n.timeSec, this.offsetSec);
      if (at > mediaT + LOOKAHEAD) break;
      const s = sfxOf(n.kind);
      if (s && at >= mediaT - 0.05) this.sfx.hit(s.kind, s.big, stream.pan, ctxNow + (at - mediaT));
      stream.idx++;
    }
  }

  async play() {
    if (!this.audio) return;
    await this.sfx.resume();
    // an ended track restarts from 0 on play(): rewind first, or the hit cursor stays at the end
    if (this.audio.ended || this.audio.currentTime >= this.duration - 0.05) this.audio.currentTime = 0;
    this.seekStreams(this.audio.currentTime);
    await this.audio.play();
    const ctx = this.sfx.ac();
    const loop = () => {
      if (!this.audio) return;
      const t = this.audio.currentTime;
      this.onTick(t);
      if (this.sfxSource === "gt" || this.sfxSource === "both") this.schedule(this.gt, t, ctx.currentTime);
      if (this.sfxSource === "pred" || this.sfxSource === "both") this.schedule(this.pred, t, ctx.currentTime);
      if (!this.audio.paused) this.raf = requestAnimationFrame(loop);
    };
    cancelAnimationFrame(this.raf);
    this.raf = requestAnimationFrame(loop);
  }

  pause() {
    cancelAnimationFrame(this.raf);
    this.audio?.pause();
  }

  seek(t: number) {
    if (!this.audio) return;
    t = Math.max(0, Math.min(t, this.duration || t));
    if (this.audio.seeking) {
      this.pendingSeek = t;
      if (!this.playing) this.onTick(t);
      return;
    }
    this.pendingSeek = null;
    this.audio.currentTime = t;
    this.seekStreams(t);
    if (!this.playing) this.onTick(t);
  }
}

export function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}
