import { DemoPlayer, SfxEngine, fmtTime, type SfxSource } from "./demoPlayer";
import { LaneRenderer } from "./laneRenderer";
import { parseTja } from "./tjaParser";
import type { ManifestEntry, ParsedSong, TimedNote } from "./types";

const COURSES = ["Easy", "Normal", "Hard", "Oni"];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

async function fetchText(url: string): Promise<string> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} ${url}`);
  return r.text();
}

const audioUrl = (e: ManifestEntry) => "/api/audio/" + encodeURI(e.audio.replace(/^dataset\/ESE\//, ""));
const tjaUrl = (p: string) => "/api/golden/" + encodeURI(p.replace(/^golden\//, ""));

function stats(events: TimedNote[]): string {
  const hits = events.filter((e) => /^(don|ka)/.test(e.kind));
  const ka = hits.filter((e) => e.kind.startsWith("ka")).length;
  const big = hits.filter((e) => e.kind.endsWith("_big")).length;
  const sus = events.filter((e) => /^(roll|balloon)_(start|big)$/.test(e.kind)).length;
  if (!hits.length) return "нет нот";
  return `${hits.length} нот · KA ${Math.round((100 * ka) / hits.length)}% · больших ${big} · роллов ${sus}`;
}

/** Notes to sound: hits as they are, plus a drum roll (16ths at the song's BPM, at most
 * ~16 hits/s) from each roll/balloon head to its END. */
function sfxNotes(events: TimedNote[], bpm: number): TimedNote[] {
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

async function boot() {
  const trackSelect = $<HTMLSelectElement>("track-select");
  const courseSeg = $("course-seg");
  const sfxSeg = $("sfx-seg");
  const btnPlay = $<HTMLButtonElement>("btn-play");
  const seek = $<HTMLInputElement>("seek");
  const timeEl = $("time-display");
  const durEl = $("dur-display");
  const statsGt = $("stats-gt");
  const statsPred = $("stats-pred");

  const laneGt = new LaneRenderer($<HTMLCanvasElement>("canvas-gt"));
  const lanePred = new LaneRenderer($<HTMLCanvasElement>("canvas-pred"));
  const sfx = new SfxEngine();

  let course = localStorage.getItem("taiko.course") ?? "Oni";
  let current: ManifestEntry | null = null;
  let gtSong: ParsedSong | null = null;
  let predSong: ParsedSong | null = null;
  let seeking = false;

  const draw = (t: number) => {
    laneGt.draw(t);
    lanePred.draw(t);
    timeEl.textContent = fmtTime(t);
    if (!seeking) seek.value = String(t);
  };

  const player = new DemoPlayer(draw, () => setPlaying(false), sfx);

  function setPlaying(on: boolean) {
    btnPlay.textContent = on ? "❚❚" : "▶";
    btnPlay.classList.toggle("on", on);
  }

  const resize = () => {
    laneGt.resize();
    lanePred.resize();
    draw(player.currentTime);
  };
  window.addEventListener("resize", resize);

  function markSeg(seg: HTMLElement, attr: string, value: string) {
    seg.querySelectorAll<HTMLButtonElement>(`button[${attr}]`).forEach((b) => b.classList.toggle("on", b.getAttribute(attr) === value));
  }

  function applyCourse() {
    if (!gtSong || !predSong) return;
    const avail = COURSES.filter((c) => gtSong!.courses.has(c));
    if (!avail.includes(course)) course = avail[avail.length - 1] ?? course;
    courseSeg.querySelectorAll<HTMLButtonElement>("button[data-course]").forEach((b) => {
      b.disabled = !avail.includes(b.dataset.course!);
    });
    markSeg(courseSeg, "data-course", course);
    const gt = gtSong.courses.get(course);
    const pr = predSong.courses.get(course);
    laneGt.setBpm(gtSong.bpm);
    lanePred.setBpm(gtSong.bpm);
    laneGt.setChart(gt?.events ?? [], gt?.bars ?? [], gtSong.offsetSec);
    lanePred.setChart(pr?.events ?? [], pr?.bars ?? [], predSong.offsetSec);
    player.setOffset(gtSong.offsetSec);
    player.setNoteStreams(sfxNotes(gt?.events ?? [], gtSong.bpm), sfxNotes(pr?.events ?? [], gtSong.bpm));
    statsGt.textContent = stats(gt?.events ?? []);
    statsPred.textContent = stats(pr?.events ?? []);
    draw(player.currentTime);
  }

  async function loadTrack(entry: ManifestEntry) {
    player.pause();
    setPlaying(false);
    current = entry;
    localStorage.setItem("taiko.track", entry.id);
    statsGt.textContent = statsPred.textContent = "загрузка…";
    const [g, p] = await Promise.all([fetchText(tjaUrl(entry.gt_tja)), fetchText(tjaUrl(entry.pred_tja))]);
    gtSong = parseTja(g);
    predSong = parseTja(p);
    await player.loadAudio(audioUrl(entry), (d) => {
      seek.max = String(d || 1);
      durEl.textContent = fmtTime(d);
    });
    player.seek(0);
    applyCourse();
  }

  async function togglePlay() {
    if (!current) return;
    if (player.playing) {
      player.pause();
      setPlaying(false);
    } else {
      setPlaying(true);
      await player.play();
    }
  }

  // --- wiring
  const manifest: ManifestEntry[] = await fetch("/api/manifest.json").then((r) => r.json());
  manifest.sort((a, b) => a.title.localeCompare(b.title));
  for (const e of manifest) {
    const opt = document.createElement("option");
    opt.value = e.id;
    opt.textContent = e.title.replace(/^\d+\s+[^/]+\//, "");
    trackSelect.appendChild(opt);
  }
  trackSelect.addEventListener("change", () => {
    const e = manifest.find((m) => m.id === trackSelect.value);
    if (e) void loadTrack(e);
  });

  courseSeg.addEventListener("click", (ev) => {
    const b = (ev.target as HTMLElement).closest<HTMLButtonElement>("button[data-course]");
    if (!b || b.disabled) return;
    course = b.dataset.course!;
    localStorage.setItem("taiko.course", course);
    applyCourse();
  });

  const setSfx = (v: SfxSource) => {
    player.setSfxSource(v);
    markSeg(sfxSeg, "data-sfx", v);
    localStorage.setItem("taiko.sfx", v);
  };
  sfxSeg.addEventListener("click", (ev) => {
    const b = (ev.target as HTMLElement).closest<HTMLButtonElement>("button[data-sfx]");
    if (b) setSfx(b.dataset.sfx as SfxSource);
  });
  setSfx((localStorage.getItem("taiko.sfx") as SfxSource) ?? "pred");

  const volMusic = $<HTMLInputElement>("vol-music");
  const volSfx = $<HTMLInputElement>("vol-sfx");
  volMusic.value = localStorage.getItem("taiko.volMusic") ?? volMusic.value;
  volSfx.value = localStorage.getItem("taiko.volSfx") ?? volSfx.value;
  const applyVol = () => {
    player.setMusicVolume(Number(volMusic.value));
    sfx.setVolume(Number(volSfx.value));
    localStorage.setItem("taiko.volMusic", volMusic.value);
    localStorage.setItem("taiko.volSfx", volSfx.value);
  };
  volMusic.addEventListener("input", applyVol);
  volSfx.addEventListener("input", applyVol);
  applyVol();

  btnPlay.addEventListener("click", () => void togglePlay());
  seek.addEventListener("input", () => {
    seeking = true;
    player.seek(Number(seek.value));
    seeking = false;
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.target instanceof HTMLSelectElement || ev.target instanceof HTMLInputElement && ev.target.type !== "range") return;
    if (ev.code === "Space") {
      ev.preventDefault();
      void togglePlay();
    } else if (ev.code === "ArrowLeft" || ev.code === "ArrowRight") {
      ev.preventDefault();
      player.seek(player.currentTime + (ev.code === "ArrowLeft" ? -5 : 5));
    } else if (/^Digit[1-4]$/.test(ev.code)) {
      const c = COURSES[Number(ev.code.slice(5)) - 1];
      if (gtSong?.courses.has(c)) {
        course = c;
        localStorage.setItem("taiko.course", c);
        applyCourse();
      }
    }
  });

  resize();
  const first = manifest.find((m) => m.id === localStorage.getItem("taiko.track")) ?? manifest[0];
  if (first) {
    trackSelect.value = first.id;
    await loadTrack(first);
  }
}

boot().catch((err: unknown) => {
  console.error(err);
  const el = document.getElementById("stats-gt");
  if (el) el.textContent = `Ошибка: ${err instanceof Error ? err.message : String(err)}`;
});
