/** Labels on a 4/4 constant-BPM grid → TJA text (as tickchart.to_tja writes it), with gogo
 * sections, demo start and score values. */

import { TICKS_PER_BAR, type Grid } from "./grid.ts";
import { scoreValues } from "./meta.ts";
import { balloonCounts } from "./post.ts";

// class → TJA char: END is '8', BALLOON_BIG is '9'
const CHAR = ["0", "1", "2", "3", "4", "5", "6", "7", "9", "8"];
/** Courses in the order charts list them, hardest first. */
const TJA_ORDER = ["Edit", "Oni", "Hard", "Normal", "Easy"];
export const MAKER = "taiko-ai-generator";

const fmt = (x: number) => x.toFixed(6).replace(/\.?0+$/, "");

function gcd(a: number, b: number): number {
  while (b) [a, b] = [b, a % b];
  return a;
}

export interface CourseChart {
  course: string;
  level: number;
  labels: Int8Array;
}

export interface SongHeader {
  title: string;
  subtitle?: string;
  genre?: string;
  wave: string;
  demoStart?: number | null;
}

/** One bar as TJA rows: notes at the coarsest step that fits, a #GOGOSTART / #GOGOEND line where
 * gogo changes inside the bar. */
function barRows(bar: Int8Array, gogo: Uint8Array | null, b0: number, prevGogo: number): string[] {
  let step = TICKS_PER_BAR;
  const change = (i: number) => (gogo ? gogo[b0 + i] !== (i === 0 ? prevGogo : gogo[b0 + i - 1]) : false);
  for (let i = 0; i < bar.length; i++) if (bar[i] || change(i)) step = gcd(step, i);
  const rows: string[] = [];
  let row = "";
  for (let i = 0; i < bar.length; i += step) {
    if (change(i)) {
      if (row) rows.push(row);
      row = "";
      rows.push(gogo![b0 + i] ? "#GOGOSTART" : "#GOGOEND");
    }
    row += CHAR[bar[i]];
  }
  rows.push(row + ",");
  return rows;
}

export function toTja(grid: Grid, courses: CourseChart[], head: SongHeader, gogo: Uint8Array | null = null): string {
  const lines = [
    `TITLE:${head.title}`,
    ...(head.subtitle ? [`SUBTITLE:--${head.subtitle}`] : []),
    ...(head.genre ? [`GENRE:${head.genre}`] : []),
    `MAKER:${MAKER}`,
    `BPM:${fmt(grid.barBpm[0] ?? grid.bpm)}`,
    `WAVE:${head.wave}`,
    `OFFSET:${fmt(-grid.start)}`,
    ...(head.demoStart != null ? [`DEMOSTART:${head.demoStart.toFixed(3)}`] : []),
    "SONGVOL:100",
    "SEVOL:100",
    "SCOREMODE:2",
    "",
  ];
  const sorted = [...courses].sort((a, b) => TJA_ORDER.indexOf(a.course) - TJA_ORDER.indexOf(b.course));
  for (const c of sorted) {
    const sc = scoreValues(c.labels, gogo);
    lines.push(`COURSE:${c.course}`, `LEVEL:${c.level}`, `BALLOON:${balloonCounts(c.labels, c.course, grid.bpm).join(",")}`,
      `SCOREINIT:${sc.init},${sc.shin}`, `SCOREDIFF:${sc.diff}`, "", "#START");
    let prev = 0;
    for (let b = 0; b * TICKS_PER_BAR < c.labels.length; b++) {
      const b0 = b * TICKS_PER_BAR;
      if (b > 0 && grid.barBpm[b] !== grid.barBpm[b - 1]) lines.push(`#BPMCHANGE ${fmt(grid.barBpm[b])}`);
      lines.push(...barRows(c.labels.subarray(b0, b0 + TICKS_PER_BAR), gogo, b0, prev));
      if (gogo) prev = gogo[Math.min(b0 + TICKS_PER_BAR, gogo.length) - 1];
    }
    if (prev) lines.push("#GOGOEND");
    lines.push("#END", "");
  }
  return lines.join("\n");
}
