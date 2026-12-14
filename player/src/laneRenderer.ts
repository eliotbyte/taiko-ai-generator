import type { NoteKind, SustainSpan, TimedNote } from "./types";
import { chartToMedia } from "./timing";

const DON = "#f2502e";
const KA = "#47b8d4";
const ROLL = "#f7c531";
const BALLOON = "#f28a2e";
/** outline width in CSS px, the same as the page's */
const OL = 4;
const INK = "#1d1626";

function noteColor(kind: NoteKind): string | null {
  switch (kind) {
    case "don":
    case "don_big":
    case "don_2p":
      return DON;
    case "ka":
    case "ka_big":
    case "ka_2p":
      return KA;
    case "roll_start":
    case "roll_big":
      return ROLL;
    case "balloon_start":
    case "balloon_big":
      return BALLOON;
    default:
      return null;
  }
}

const isBig = (k: NoteKind) => k.endsWith("_big");
const isSustainHead = (k: NoteKind) =>
  k === "roll_start" || k === "roll_big" || k === "balloon_start" || k === "balloon_big";

/** Roll / balloon spans from head to END (or a short stub when the END is missing). */
export function buildSustainSpans(events: TimedNote[], offsetSec: number): SustainSpan[] {
  const sorted = [...events].sort((a, b) => a.timeSec - b.timeSec);
  const spans: SustainSpan[] = [];
  let open: { start: number; big: boolean; kind: "roll" | "balloon" } | null = null;
  for (const e of sorted) {
    const t = chartToMedia(e.timeSec, offsetSec);
    if (e.kind === "roll_end") {
      if (open) spans.push({ startMedia: open.start, endMedia: t, big: open.big, kind: open.kind });
      open = null;
    } else if (isSustainHead(e.kind) && !open) {
      open = { start: t, big: isBig(e.kind), kind: e.kind.startsWith("roll") ? "roll" : "balloon" };
    }
  }
  if (open) spans.push({ startMedia: open.start, endMedia: open.start + 0.4, big: open.big, kind: open.kind });
  return spans;
}

interface Bar {
  media: number;
  gogo: boolean;
}

export class LaneRenderer {
  private ctx: CanvasRenderingContext2D;
  private w = 0;
  private h = 0;
  private notes: { media: number; kind: NoteKind; color: string; big: boolean }[] = [];
  private spans: SustainSpan[] = [];
  private bars: Bar[] = [];
  lookAheadSec = 2.0;
  readonly hitXRatio = 0.13;

  constructor(private canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("no 2d context");
    this.ctx = ctx;
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.floor(rect.width * dpr);
    this.canvas.height = Math.floor(rect.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = rect.width;
    this.h = rect.height;
  }

  /** Scroll speed like the game: about 1.3 bars of 4/4 across the lane at the song's BPM. */
  setBpm(bpm: number) {
    this.lookAheadSec = Math.min(2.4, Math.max(0.9, (1.3 * 240) / Math.max(40, bpm)));
  }

  setChart(events: TimedNote[], bars: { timeSec: number; gogo: boolean }[], offsetSec: number) {
    this.spans = buildSustainSpans(events, offsetSec);
    this.notes = events
      .filter((e) => !isSustainHead(e.kind) && noteColor(e.kind))
      .map((e) => ({ media: chartToMedia(e.timeSec, offsetSec), kind: e.kind, color: noteColor(e.kind)!, big: isBig(e.kind) }))
      .sort((a, b) => a.media - b.media);
    this.bars = bars.map((b) => ({ media: chartToMedia(b.timeSec, offsetSec), gogo: b.gogo }));
  }

  private x(media: number, t0: number, hitX: number): number {
    return hitX + ((media - t0) / this.lookAheadSec) * (this.w - hitX);
  }

  private drawNote(x: number, y: number, r: number, color: string) {
    const c = this.ctx;
    c.beginPath();
    c.arc(x, y, r + OL, 0, Math.PI * 2);
    c.fillStyle = INK;
    c.fill();
    c.beginPath();
    c.arc(x, y, r, 0, Math.PI * 2);
    c.fillStyle = "#fbf6ec";
    c.fill();
    c.beginPath();
    c.arc(x, y, r * 0.8, 0, Math.PI * 2);
    c.fillStyle = color;
    c.fill();
    c.beginPath();
    c.arc(x - r * 0.22, y - r * 0.25, r * 0.28, 0, Math.PI * 2);
    c.fillStyle = "rgba(255,255,255,0.22)";
    c.fill();
  }

  draw(t0: number) {
    const c = this.ctx;
    const { w, h } = this;
    if (!w || !h) return;
    const hitX = Math.max(70, w * this.hitXRatio);
    const y = h / 2;
    const r = h * 0.17;
    const rBig = h * 0.26;
    const t1 = t0 + this.lookAheadSec;

    c.clearRect(0, 0, w, h);
    c.fillStyle = "#26232b";
    c.fillRect(0, 0, w, h);

    // GOGO segments
    for (let i = 0; i < this.bars.length; i++) {
      const b = this.bars[i];
      if (!b.gogo) continue;
      const end = this.bars[i + 1]?.media ?? b.media + 2;
      if (end < t0 - 0.3 || b.media > t1) continue;
      const xa = Math.max(0, this.x(b.media, t0, hitX));
      const xb = Math.min(w, this.x(end, t0, hitX));
      const g = c.createLinearGradient(0, 0, 0, h);
      g.addColorStop(0, "rgba(255,140,40,0.20)");
      g.addColorStop(1, "rgba(255,80,40,0.06)");
      c.fillStyle = g;
      c.fillRect(xa, 0, xb - xa, h);
    }

    // track band
    c.fillStyle = "#34303a";
    c.fillRect(0, y - h * 0.36, w, h * 0.72);

    // bar lines
    c.strokeStyle = "rgba(255,255,255,0.28)";
    c.lineWidth = 1.5;
    for (const b of this.bars) {
      if (b.media < t0 - 0.3 || b.media > t1) continue;
      const bx = this.x(b.media, t0, hitX);
      c.beginPath();
      c.moveTo(bx, y - h * 0.36);
      c.lineTo(bx, y + h * 0.36);
      c.stroke();
    }

    // hit target
    c.beginPath();
    c.arc(hitX, y, rBig + 2, 0, Math.PI * 2);
    c.fillStyle = "#211e25";
    c.fill();
    c.lineWidth = 2.5;
    c.strokeStyle = "rgba(255,255,255,0.35)";
    c.beginPath();
    c.arc(hitX, y, rBig, 0, Math.PI * 2);
    c.stroke();
    c.beginPath();
    c.arc(hitX, y, r, 0, Math.PI * 2);
    c.stroke();

    // hit flashes: notes that crossed the line in the last 0.18 s
    for (const n of this.notes) {
      const dt = t0 - n.media;
      if (dt < 0) break;
      if (dt > 0.18) continue;
      const k = dt / 0.18;
      c.beginPath();
      c.arc(hitX, y, (n.big ? rBig : r) * (1 + k * 0.9), 0, Math.PI * 2);
      c.strokeStyle = n.color;
      c.globalAlpha = 1 - k;
      c.lineWidth = 5;
      c.stroke();
      c.globalAlpha = 1;
    }

    // roll / balloon bodies (drawn far to near so heads overlap correctly)
    for (const s of [...this.spans].reverse()) {
      if (s.endMedia < t0 || s.startMedia > t1) continue;
      const rr = s.big ? rBig : r;
      const xa = s.startMedia <= t0 ? hitX : this.x(s.startMedia, t0, hitX);
      const xb = Math.min(w + rr, this.x(s.endMedia, t0, hitX));
      const color = s.kind === "roll" ? ROLL : BALLOON;
      // a stadium from the head to the tail with the note's own layers: outline, white rim, colour
      const len = Math.max(0, xb - xa);
      const layer = (rad: number, fill: string) => {
        c.fillStyle = fill;
        c.beginPath();
        c.roundRect(xa - rad, y - rad, len + 2 * rad, 2 * rad, rad);
        c.fill();
      };
      layer(rr + OL, INK);
      layer(rr, "#fbf6ec");
      layer(rr * 0.8, color);
      this.drawNote(xa, y, rr, color);
    }

    // notes, far ones first
    for (let i = this.notes.length - 1; i >= 0; i--) {
      const n = this.notes[i];
      if (n.media > t1 + 0.1 || n.media < t0 - 0.02) continue;
      this.drawNote(this.x(n.media, t0, hitX), y, n.big ? rBig : r, n.color);
    }
  }
}
