import type { TimedNote } from "./types";

export function stats(events: TimedNote[]): string {
  const hits = events.filter((e) => /^(don|ka)/.test(e.kind));
  const ka = hits.filter((e) => e.kind.startsWith("ka")).length;
  const big = hits.filter((e) => e.kind.endsWith("_big")).length;
  const sus = events.filter((e) => /^(roll|balloon)_(start|big)$/.test(e.kind)).length;
  if (!hits.length) return "no notes";
  return `${hits.length} notes · KA ${Math.round((100 * ka) / hits.length)}% · big ${big} · rolls ${sus}`;
}

/** Notes to sound: hits as they are, plus a drum roll (16ths at the song's BPM, at most
 * ~16 hits/s) from each roll/balloon head to its END. */
export function sfxNotes(events: TimedNote[], bpm: number): TimedNote[] {
  const out: TimedNote[] = [];
  const step = Math.max(1 / 16, 60 / Math.max(40, bpm) / 4);
  let open: TimedNote | null = null;
  for (const e of [...events].sort((a, b) => a.timeSec - b.timeSec)) {
    if (/^(roll|balloon)_(start|big)$/.test(e.kind)) {
      if (!open) open = e;
      continue;
    }
    if (e.kind === "roll_end") {
      if (open) {
        const big = open.kind.endsWith("_big");
        for (let t = open.timeSec; t < e.timeSec - 1e-3; t += step) {
          out.push({ ...open, timeSec: t, kind: big ? "don_big" : "don" });
        }
      }
      open = null;
      continue;
    }
    out.push(e);
  }
  if (open) out.push({ ...open, kind: open.kind.endsWith("_big") ? "don_big" : "don" });
  return out;
}
