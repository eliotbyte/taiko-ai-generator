import type { NoteKind, ParsedCourse, ParsedSong, TimedNote } from "./types";

const NOTE_CHARS = new Set("0123456789ABF");

const CHAR_KIND: Record<string, NoteKind> = {
  "0": "rest",
  "1": "don",
  "2": "ka",
  "3": "don_big",
  "4": "ka_big",
  "5": "roll_start",
  "6": "roll_big",
  "7": "balloon_start",
  "8": "roll_end",
  "9": "balloon_big",
  A: "don_2p",
  B: "ka_2p",
  F: "hidden",
};

interface ParserState {
  bpm: number;
  measureNum: number;
  measureDen: number;
  chartMs: number;
  delayPending: number;
  gogo: boolean;
  measureSegments: string[];
}

function msPerMeasure(bpm: number, num: number, den: number): number {
  return (60000 * (num / den) * 4) / bpm;
}

function parseCourse(
  name: string,
  body: string,
  offsetSec: number,
  initialBpm: number,
): ParsedCourse {
  const offsetMs = offsetSec * 1000;
  const state: ParserState = {
    bpm: initialBpm,
    measureNum: 4,
    measureDen: 4,
    chartMs: 0,
    delayPending: 0,
    gogo: false,
    measureSegments: [],
  };
  const events: TimedNote[] = [];

  const flushMeasure = () => {
    const segs = state.measureSegments;
    state.measureSegments = [];
    const barLen = segs.reduce((n, s) => n + s.length, 0);
    const msMeas = msPerMeasure(state.bpm, state.measureNum, state.measureDen);

    if (barLen === 0) {
      if (state.delayPending) {
        state.chartMs += state.delayPending;
        state.delayPending = 0;
      }
      state.chartMs += msMeas;
      return;
    }

    const inc = msMeas / barLen;
    for (const seg of segs) {
      for (const ch of seg) {
        if (!NOTE_CHARS.has(ch)) {
          state.chartMs += inc;
          continue;
        }
        if (state.delayPending) {
          state.chartMs += state.delayPending;
          state.delayPending = 0;
        }
        const kind = CHAR_KIND[ch] ?? "other";
        if (kind !== "rest") {
          events.push({
            timeSec: (offsetMs + state.chartMs) / 1000,
            kind,
            gogo: state.gogo,
            char: ch,
          });
        }
        state.chartMs += inc;
      }
    }
  };

  const handleCommand = (line: string) => {
    const m = line.match(/^#([A-Z][A-Z0-9_]*)\s*(.*)$/i);
    if (!m) return;
    let cmd = m[1].toUpperCase();
    const arg = m[2].trim();
    if (cmd === "SCROL") cmd = "SCROLL";

    if (cmd === "MEASURE") {
      const [a, b] = arg.split("/");
      if (a && b) {
        state.measureNum = parseInt(a, 10);
        state.measureDen = parseInt(b, 10);
      }
      return;
    }
    if (cmd === "BPMCHANGE") {
      state.bpm = parseFloat(arg.split(/[\s,]+/)[0]);
      return;
    }
    if (cmd === "DELAY") {
      state.delayPending += parseFloat(arg) * 1000;
      return;
    }
    if (cmd === "GOGOSTART") {
      state.gogo = true;
      return;
    }
    if (cmd === "GOGOEND") {
      state.gogo = false;
    }
  };

  for (const rawLine of body.split(/\r?\n/)) {
    const line = rawLine.replace(/\/\/.*$/, "").trim();
    if (!line) continue;
    if (line.startsWith("#")) {
      handleCommand(line);
      continue;
    }
    let rest = line;
    while (rest.includes(",")) {
      const idx = rest.indexOf(",");
      const before = rest.slice(0, idx);
      rest = rest.slice(idx + 1);
      if (before) state.measureSegments.push(before);
      flushMeasure();
    }
    if (rest) state.measureSegments.push(rest);
  }
  if (state.measureSegments.length) flushMeasure();

  return { name, events, bpm: initialBpm, offsetSec };
}

function metaValue(block: string, key: string): string | undefined {
  const re = new RegExp(`^${key}\\s*:(.*)$`, "im");
  const m = block.match(re);
  return m?.[1]?.trim();
}

export function parseTja(text: string): ParsedSong {
  const parts = text.split(/^COURSE\s*:/im);
  const header = parts[0] ?? "";
  const title = metaValue(header, "TITLE") ?? "Unknown";
  const wave = metaValue(header, "WAVE") ?? "";
  const offsetSec = parseFloat(metaValue(header, "OFFSET") ?? "0");
  const bpm = parseFloat(metaValue(header, "BPM") ?? "120");
  const demoRaw = metaValue(header, "DEMOSTART");
  const demoStartSec = demoRaw ? parseFloat(demoRaw) : null;

  const courses = new Map<string, ParsedCourse>();

  for (let i = 1; i < parts.length; i++) {
    const block = parts[i];
    const lines = block.split(/\r?\n/);
    const rawName = lines[0]?.trim() ?? "Unknown";
    const name = rawName.replace(/^[\*:]\s*/, "").trim();
    const startIdx = block.search(/#START/i);
    if (startIdx < 0) continue;
    const body = block.slice(startIdx);
    const endIdx = body.search(/#END/i);
    const notation = endIdx >= 0 ? body.slice(0, endIdx) : body;
    courses.set(name, parseCourse(name, notation, offsetSec, bpm));
  }

  return { title, wave, offsetSec, bpm, demoStartSec, courses };
}

export function courseHasRollEnd(events: TimedNote[]): boolean {
  return events.some((e) => e.kind === "roll_end");
}

export function notesForCourse(
  song: ParsedSong,
  course: string,
): TimedNote[] {
  const c = song.courses.get(course);
  if (!c) return [];
  const hasRollEnd = courseHasRollEnd(c.events);
  let inSustain = false;
  return c.events.filter((e) => {
    if (e.kind === "roll_end") {
      inSustain = false;
      return false;
    }
    if (
      e.kind === "roll_start" ||
      e.kind === "roll_big" ||
      e.kind === "balloon_start" ||
      e.kind === "balloon_big"
    ) {
      if (hasRollEnd && inSustain) return false;
      inSustain = true;
      return true;
    }
    if (e.kind === "rest" || e.kind === "hidden") return false;
    return true;
  });
}
