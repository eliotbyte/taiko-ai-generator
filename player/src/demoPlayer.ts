import type { TimedNote } from "./types";
import { chartToMedia } from "./timing";

export type SfxSource = "off" | "gt" | "pred" | "both";

export class SfxEngine {
  private ctx: AudioContext | null = null;

  private ac(): AudioContext {
    if (!this.ctx) this.ctx = new AudioContext();
    return this.ctx;
  }

  async resume() {
    const ctx = this.ac();
    if (ctx.state === "suspended") await ctx.resume();
  }

  playDon(pan = 0) {
    this.hit("don", pan);
  }

  playKa(pan = 0) {
    this.hit("ka", pan);
  }

  private hit(kind: "don" | "ka", pan: number) {
    const ctx = this.ac();
    const t0 = ctx.currentTime;

    const osc = ctx.createOscillator();
    const noise = ctx.createBufferSource();
    const noiseBuf = ctx.createBuffer(1, ctx.sampleRate * 0.04, ctx.sampleRate);
    const data = noiseBuf.getChannelData(0);
    for (let i = 0; i < data.length; i++) {
      data[i] = (Math.random() * 2 - 1) * (1 - i / data.length);
    }

    const oscGain = ctx.createGain();
    const noiseGain = ctx.createGain();
    const panner = ctx.createStereoPanner();
    const master = ctx.createGain();

    if (kind === "don") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(220, t0);
      osc.frequency.exponentialRampToValueAtTime(90, t0 + 0.07);
      oscGain.gain.setValueAtTime(0.9, t0);
      oscGain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.1);
      noiseGain.gain.setValueAtTime(0.35, t0);
      noiseGain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.04);
    } else {
      osc.type = "square";
      osc.frequency.setValueAtTime(920, t0);
      osc.frequency.exponentialRampToValueAtTime(520, t0 + 0.045);
      oscGain.gain.setValueAtTime(0.55, t0);
      oscGain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.06);
      noiseGain.gain.setValueAtTime(0.2, t0);
      noiseGain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.025);
    }

    panner.pan.value = Math.max(-1, Math.min(1, pan));
    master.gain.value = 1.0;

    noise.buffer = noiseBuf;
    osc.connect(oscGain);
    noise.connect(noiseGain);
    oscGain.connect(panner);
    noiseGain.connect(panner);
    panner.connect(master);
    master.connect(ctx.destination);

    osc.start(t0);
    noise.start(t0);
    osc.stop(t0 + 0.12);
    noise.stop(t0 + 0.05);
  }
}

function playNote(sfx: SfxEngine, note: TimedNote, pan: number) {
  const k = note.kind;
  if (
    k === "don" ||
    k === "don_big" ||
    k === "don_2p" ||
    k === "roll_start" ||
    k === "roll_big" ||
    k === "balloon_start" ||
    k === "balloon_big"
  ) {
    sfx.playDon(pan);
  } else if (k === "ka" || k === "ka_big" || k === "ka_2p") {
    sfx.playKa(pan);
  }
}

interface NoteStream {
  notes: TimedNote[];
  idx: number;
  pan: number;
}

function seekStream(stream: NoteStream, offsetSec: number, mediaFrom: number) {
  let i = 0;
  while (
    i < stream.notes.length &&
    chartToMedia(stream.notes[i].timeSec, offsetSec) < mediaFrom - 0.001
  ) {
    i++;
  }
  stream.idx = i;
}

export class DemoPlayer {
  private audio: HTMLAudioElement | null = null;
  private raf = 0;
  private gt: NoteStream = { notes: [], idx: 0, pan: -0.35 };
  private pred: NoteStream = { notes: [], idx: 0, pan: 0.35 };
  private sfxSource: SfxSource = "pred";
  private offsetSec = 0;
  private startMediaSec = 0;
  private onTick: (timeSec: number) => void;
  private onEnd: () => void;
  private sfx: SfxEngine;

  constructor(
    onTick: (timeSec: number) => void,
    onEnd: () => void,
    sfx: SfxEngine,
  ) {
    this.onTick = onTick;
    this.onEnd = onEnd;
    this.sfx = sfx;
  }

  setSfxSource(source: SfxSource) {
    this.sfxSource = source;
  }

  setOffset(offsetSec: number) {
    this.offsetSec = offsetSec;
  }

  getOffset(): number {
    return this.offsetSec;
  }

  /** Seek playback start in audio-file seconds (e.g. DEMOSTART). */
  setStartMedia(mediaSec: number) {
    this.startMediaSec = Math.max(0, mediaSec);
  }

  getStartMedia(): number {
    return this.startMediaSec;
  }

  async loadAudio(url: string) {
    this.stop();
    this.audio = new Audio(url);
    this.audio.preload = "auto";
    await new Promise<void>((resolve, reject) => {
      this.audio!.addEventListener("canplaythrough", () => resolve(), { once: true });
      this.audio!.addEventListener("error", () => reject(new Error("audio load failed")), {
        once: true,
      });
    });
  }

  setNoteStreams(gtNotes: TimedNote[], predNotes: TimedNote[]) {
    this.gt = {
      notes: [...gtNotes].sort((a, b) => a.timeSec - b.timeSec),
      idx: 0,
      pan: -0.35,
    };
    this.pred = {
      notes: [...predNotes].sort((a, b) => a.timeSec - b.timeSec),
      idx: 0,
      pan: 0.35,
    };
  }

  private resetStreamIndices() {
    seekStream(this.gt, this.offsetSec, this.startMediaSec);
    seekStream(this.pred, this.offsetSec, this.startMediaSec);
  }

  private fireStream(stream: NoteStream, mediaTime: number) {
    while (stream.idx < stream.notes.length) {
      const hit = chartToMedia(stream.notes[stream.idx].timeSec, this.offsetSec);
      if (hit > mediaTime + 0.02) break;
      playNote(this.sfx, stream.notes[stream.idx], stream.pan);
      stream.idx++;
    }
  }

  async play() {
    if (!this.audio) return;
    await this.sfx.resume();
    this.audio.currentTime = this.startMediaSec;
    this.resetStreamIndices();
    void this.audio.play();
    const loop = () => {
      if (!this.audio) return;
      const t = this.audio.currentTime;
      this.onTick(t);

      if (this.sfxSource === "gt" || this.sfxSource === "both") {
        this.fireStream(this.gt, t);
      }
      if (this.sfxSource === "pred" || this.sfxSource === "both") {
        this.fireStream(this.pred, t);
      }

      if (this.audio.ended) {
        this.onEnd();
        return;
      }
      this.raf = requestAnimationFrame(loop);
    };
    cancelAnimationFrame(this.raf);
    this.raf = requestAnimationFrame(loop);
  }

  stop() {
    cancelAnimationFrame(this.raf);
    if (this.audio) {
      this.audio.pause();
      this.audio.currentTime = this.startMediaSec;
    }
    this.resetStreamIndices();
    this.onTick(this.startMediaSec);
  }

  get duration(): number {
    return this.audio?.duration ?? 0;
  }
}

export function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}
