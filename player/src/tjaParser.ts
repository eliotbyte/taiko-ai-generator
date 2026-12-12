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

function msPerMeasure(bpm: number, num: number, den: number): number {
  return (60000 * (num / den) * 4) / bpm;
}

type Token = string | [cmd: string, arg: string];

const STREAM_COMMANDS = new Set(["BPMCHANGE", "DELAY", "SCROLL", "GOGOSTART", "GOGOEND", "MEASURE"]);

/**
 * Same semantics as workspace/chart_parser.py:
 * - chart time 0 = first measure; audio time = chart time - OFFSET (see timing.ts)
 * - BPMCHANGE / DELAY / GOGO inside a measure act at their position; each char lasts
 *   msPerMeasure(current bpm, signature) / chars-in-measure
 * - #MEASURE after the first char of a measure applies from the next measure
 * - branches: only the normal (#N) branch is kept
 */
function parseCourse(
  name: string,
  body: string,
  offsetSec: number,
  initialBpm: number,
  branch = "N",
): ParsedCourse {
  let bpm = initialBpm;
  let num = 4;
  let den = 4;
  let chartMs = 0;
  let gogo = false;
  let inBranch = false;
  let skip = false;
  let tokens: Token[] = [];
  const events: TimedNote[] = [];
  const bars: { timeSec: number; gogo: boolean }[] = [];

  const apply = (cmd: string, arg: string) => {
    if (cmd === "MEASURE") {
      const [a, b] = arg.split("/");
      if (a && b) {
        num = parseInt(a, 10);
        den = parseInt(b, 10);
      }
    } else if (cmd === "BPMCHANGE") {
      const v = parseFloat(arg.split(/[\s,]+/)[0]);
      if (Number.isFinite(v) && v > 0) bpm = v;
    } else if (cmd === "DELAY") {
      const v = parseFloat(arg);
      if (Number.isFinite(v)) chartMs += v * 1000;
    } else if (cmd === "GOGOSTART") gogo = true;
    else if (cmd === "GOGOEND") gogo = false;
  };

  const flush = () => {
    const toks = tokens;
    tokens = [];
    const barLen = toks.filter((t) => typeof t === "string").length;
    if (barLen === 0) {
      for (const t of toks) apply(t[0], t[1]);
      bars.push({ timeSec: chartMs / 1000, gogo });
      chartMs += msPerMeasure(bpm, num, den);
      return;
    }
    const deferred: [string, string][] = [];
    let sig: [number, number] | null = null; // fixed at the measure's first char
    for (const t of toks) {
      if (typeof t !== "string") {
        if (t[0] === "MEASURE" && sig) deferred.push(t);
        else apply(t[0], t[1]);
        continue;
      }
      if (!sig) bars.push({ timeSec: chartMs / 1000, gogo });
      sig ??= [num, den];
      const kind = CHAR_KIND[t] ?? (NOTE_CHARS.has(t) ? "other" : "rest");
      if (kind !== "rest") events.push({ timeSec: chartMs / 1000, kind, gogo, char: t });
      chartMs += msPerMeasure(bpm, sig[0], sig[1]) / barLen;
    }
    for (const t of deferred) apply(t[0], t[1]);
  };

  for (const rawLine of body.split(/\r?\n/)) {
    const line = rawLine.replace(/\/\/.*$/, "").trim();
    if (!line) continue;
    if (line.startsWith("#")) {
      const m = line.match(/^#([A-Z][A-Z0-9_]*)\s*(.*)$/i);
      if (!m) continue;
      let cmd = m[1].toUpperCase();
      if (cmd === "SCROL") cmd = "SCROLL";
      const arg = m[2].trim();
      if (cmd === "BRANCHSTART") {
        inBranch = true;
        skip = false;
      } else if (cmd === "BRANCHEND") {
        inBranch = false;
        skip = false;
      } else if (cmd === "N" || cmd === "E" || cmd === "M") {
        if (inBranch) skip = cmd !== branch;
      } else if (STREAM_COMMANDS.has(cmd)) {
        if (!skip) tokens.push([cmd, arg]);
      }
      continue;
    }
    if (skip) continue;
    let rest = line.replace(/\s+/g, "");
    while (rest.includes(",")) {
      const idx = rest.indexOf(",");
      for (const ch of rest.slice(0, idx)) tokens.push(ch);
      rest = rest.slice(idx + 1);
      flush();
    }
    for (const ch of rest) tokens.push(ch);
  }
  if (tokens.some((t) => typeof t === "string")) {
    flush();
  } else for (const t of tokens) if (typeof t !== "string") apply(t[0], t[1]);

  return { name, events, bars, bpm: initialBpm, offsetSec };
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
