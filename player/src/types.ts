export type NoteKind =
  | "rest"
  | "don"
  | "ka"
  | "don_big"
  | "ka_big"
  | "roll_start"
  | "roll_big"
  | "balloon_start"
  | "balloon_big"
  | "roll_end"
  | "don_2p"
  | "ka_2p"
  | "hidden"
  | "other";

export interface TimedNote {
  timeSec: number;
  kind: NoteKind;
  gogo: boolean;
  char: string;
}

export interface SustainSpan {
  startMedia: number;
  endMedia: number;
  big: boolean;
  kind: "roll" | "balloon";
}

/** @deprecated use SustainSpan */
export type RollSpan = SustainSpan;

export interface ParsedCourse {
  name: string;
  events: TimedNote[];
  /** measure starts, chart seconds, with the GOGO state at that point */
  bars: { timeSec: number; gogo: boolean }[];
  bpm: number;
  offsetSec: number;
}

export interface ParsedSong {
  title: string;
  wave: string;
  offsetSec: number;
  bpm: number;
  demoStartSec: number | null;
  courses: Map<string, ParsedCourse>;
}

export interface ManifestEntry {
  id: string;
  title: string;
  audio: string;
  gt_tja: string;
  pred_tja: string;
  offset: number;
  bpm: number;
}
