import type { NoteKind, SustainSpan, TimedNote } from "./types";
import { chartToMedia } from "./timing";

const FILL: Partial<Record<NoteKind, string>> = {
  don: "#e74c3c",
  don_big: "#e74c3c",
  ka: "#3498db",
  ka_big: "#3498db",
  don_2p: "#e74c3c",
  ka_2p: "#3498db",
  roll_start: "#f1c40f",
  roll_big: "#f1c40f",
  balloon_start: "#e67e22",
  balloon_big: "#e67e22",
  other: "#95a5a6",
};

function noteLabel(kind: NoteKind): string | null {
  switch (kind) {
    case "don":
      return "Do";
    case "don_big":
      return "DON";
    case "ka":
      return "Ka";
    case "ka_big":
      return "KA";
    case "don_2p":
      return "DON";
    case "ka_2p":
      return "KA";
    case "roll_start":
      return "Roll";
    case "roll_big":
      return "DRUM ROLL!!";
    case "balloon_start":
      return "Balloon";
    case "balloon_big":
      return "BALLOON";
    default:
      return null;
  }
}

function isSustainHead(kind: NoteKind): boolean {
  return (
    kind === "roll_start" ||
    kind === "roll_big" ||
    kind === "balloon_start" ||
    kind === "balloon_big"
  );
}

function sustainHeadKind(span: SustainSpan): NoteKind {
  if (span.kind === "roll") return span.big ? "roll_big" : "roll_start";
  return span.big ? "balloon_big" : "balloon_start";
}

export function buildSustainSpans(
  _notes: TimedNote[],
  offsetSec: number,
  allEvents?: TimedNote[],
): SustainSpan[] {
  const events = [...(allEvents?.length ? allEvents : _notes)].sort(
    (a, b) => a.timeSec - b.timeSec || a.char.localeCompare(b.char),
  );
  const spans: SustainSpan[] = [];
  let inSustain = false;
  let open: { startMedia: number; big: boolean; kind: "roll" | "balloon" } | null =
    null;

  for (const e of events) {
    const t = chartToMedia(e.timeSec, offsetSec);
    if (e.kind === "roll_end") {
      if (open) {
        spans.push({
          startMedia: open.startMedia,
          endMedia: t,
          big: open.big,
          kind: open.kind,
        });
        open = null;
      }
      inSustain = false;
      continue;
    }
    let kind: "roll" | "balloon" | null = null;
    let big = false;
    if (e.kind === "roll_start" || e.kind === "roll_big") {
      kind = "roll";
      big = e.kind === "roll_big";
    } else if (e.kind === "balloon_start" || e.kind === "balloon_big") {
      kind = "balloon";
      big = e.kind === "balloon_big";
    }
    if (!kind) continue;
    if (!inSustain) {
      inSustain = true;
      open = { startMedia: t, big, kind };
    }
  }

  if (open) {
    spans.push({
      startMedia: open.startMedia,
      endMedia: open.startMedia + 0.4,
      big: open.big,
      kind: open.kind,
    });
  }
  return spans;
}

/** @deprecated use buildSustainSpans */
export const buildRollSpans = buildSustainSpans;

export class LaneRenderer {
  private ctx: CanvasRenderingContext2D;
  private w: number;
  private h: number;
  private notes: TimedNote[] = [];
  private sustainSpans: SustainSpan[] = [];
  private useSustainSpans = true;
  readonly lookAheadSec = 2.2;
  readonly hitXRatio = 0.12;

  constructor(private canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("no 2d context");
    this.ctx = ctx;
    this.w = canvas.width;
    this.h = canvas.height;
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

  setNotes(notes: TimedNote[], offsetSec = 0, allEvents?: TimedNote[]) {
    this.notes = notes;
    const events = allEvents?.length ? allEvents : notes;
    this.useSustainSpans = events.some((e) => e.kind === "roll_end");
    this.sustainSpans = this.useSustainSpans
      ? buildSustainSpans(notes, offsetSec, allEvents)
      : [];
  }

  private mediaToX(mediaTime: number, t0: number, hitX: number): number {
    const span = this.lookAheadSec;
    const frac = (mediaTime - t0) / span;
    return hitX + frac * (this.w - hitX - 20);
  }

  private drawNote(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    r: number,
    kind: NoteKind,
    gogo: boolean,
  ) {
    const fill = FILL[kind] ?? FILL.other!;
    ctx.fillStyle = gogo ? fill : fill;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = "#fff";
    ctx.lineWidth = Math.max(2, r * 0.1);
    ctx.stroke();

    if (gogo) {
      ctx.strokeStyle = "#ffd70088";
      ctx.lineWidth = Math.max(3, r * 0.14);
      ctx.stroke();
    }

    const label = noteLabel(kind);
    if (label) {
      const fs = Math.max(9, Math.round(r * 0.42));
      ctx.font = `bold ${fs}px system-ui,sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = "#000";
      ctx.lineWidth = 3;
      ctx.strokeText(label, x, y + r + 3);
      ctx.fillText(label, x, y + r + 3);
    }
  }

  draw(mediaTimeSec: number, offsetSec: number, label: string, accent: string) {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);

    ctx.fillStyle = "#1a1a22";
    ctx.fillRect(0, 0, this.w, this.h);
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.15;
    ctx.fillRect(0, 0, this.w, this.h);
    ctx.globalAlpha = 1;

    const hitX = this.w * this.hitXRatio;
    const y = this.h / 2;
    const smallR = this.h / 6;
    const bigR = this.h / 3;
    const padH = this.h * 0.88;
    const padW = padH * 1.05;

    ctx.fillStyle = "#3a3a42";
    ctx.fillRect(hitX - padW / 2, y - padH / 2, padW, padH);
    ctx.strokeStyle = "#666";
    ctx.lineWidth = 2;
    ctx.strokeRect(hitX - padW / 2, y - padH / 2, padW, padH);

    ctx.strokeStyle = "#ffffff44";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(hitX, 0);
    ctx.lineTo(hitX, this.h);
    ctx.stroke();

    ctx.fillStyle = "#ccc";
    ctx.font = "12px system-ui,sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(label, 8, 16);

    const t0 = mediaTimeSec;
    const t1 = mediaTimeSec + this.lookAheadSec;

    for (const span of this.sustainSpans) {
      if (span.endMedia < t0 - 0.05 || span.startMedia > t1) continue;

      const xEnd = this.mediaToX(span.endMedia, t0, hitX);
      const xStartRaw = this.mediaToX(span.startMedia, t0, hitX);
      const circleX = span.startMedia <= t0 ? hitX : xStartRaw;
      const barW = xEnd - circleX;
      if (barW < 2) continue;

      const barH = span.big ? bigR * 0.35 : smallR * 0.35;
      ctx.fillStyle = span.kind === "roll" ? "#f1c40f" : "#e67e22";
      ctx.fillRect(circleX, y - barH / 2, barW, barH);

      const r = span.big ? bigR : smallR;
      this.drawNote(ctx, circleX, y, r, sustainHeadKind(span), false);
    }

    for (const n of this.notes) {
      if (isSustainHead(n.kind) && this.useSustainSpans) continue;
      const noteMedia = chartToMedia(n.timeSec, offsetSec);
      if (noteMedia < t0 - 0.05 || noteMedia > t1) continue;
      const x = this.mediaToX(noteMedia, t0, hitX);
      const isBig =
        n.kind.includes("big") || n.kind === "don_2p" || n.kind === "ka_2p";
      const r = isBig ? bigR : smallR;
      this.drawNote(ctx, x, y, r, n.kind, n.gogo);
    }
  }
}
