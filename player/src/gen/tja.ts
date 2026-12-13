/** Labels on a 4/4 constant-BPM grid → TJA text (as tickchart.to_tja writes it). */

import { TICKS_PER_BAR, type Grid } from "./grid.ts";
import { balloonCounts } from "./post.ts";

// class → TJA char: END is '8', BALLOON_BIG is '9'
const CHAR = ["0", "1", "2", "3", "4", "5", "6", "7", "9", "8"];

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

export function toTja(grid: Grid, courses: CourseChart[], title: string, wave = "song.wav"): string {
  const lines = [`TITLE:${title}`, "SUBTITLE:--generated", `BPM:${fmt(grid.bpm)}`, `WAVE:${wave}`, `OFFSET:${fmt(-grid.start)}`, ""];
  for (const c of courses) {
    lines.push(`COURSE:${c.course}`, `LEVEL:${c.level}`, `BALLOON:${balloonCounts(c.labels).join(",")}`, "#START");
    for (let b = 0; b * TICKS_PER_BAR < c.labels.length; b++) {
      const bar = c.labels.subarray(b * TICKS_PER_BAR, (b + 1) * TICKS_PER_BAR);
      let step = TICKS_PER_BAR;
      bar.forEach((v, i) => {
        if (v) step = gcd(step, i);
      });
      let row = "";
      for (let i = 0; i < bar.length; i += step) row += CHAR[bar[i]];
      lines.push(row + ",");
    }
    lines.push("#END", "");
  }
  return lines.join("\n");
}
