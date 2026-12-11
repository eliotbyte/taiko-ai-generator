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
  sd_gt_png?: string;
  sd_mel_png?: string;
  sd_chart_png?: string;
  sd_mask_png?: string;
  sd_caption?: string;
  sd_caption_txt?: string;
  sd_meta?: string;
  /** checkpoint key → golden/*.png */
  sd_preds?: Record<string, string>;
  sd_pred_default?: string;
}
