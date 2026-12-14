import { DemoPlayer, SfxEngine, fmtTime } from "../demoPlayer";
import { LaneRenderer } from "../laneRenderer";
import { sfxNotes, stats } from "../sfx";
import { parseTja } from "../tjaParser";
import { cutAudio, type Trim } from "./trim.ts";
import type { MetaInfo, WorkerIn, WorkerOut } from "./worker.ts";
import { courseIconHtml, loadCustomIcons } from "./icons.ts";
import { zip } from "./zip.ts";
import { encodeOgg } from "./ogg.ts";
import "@fontsource/baloo-2/600.css";
import "@fontsource/baloo-2/700.css";
import "@fontsource/baloo-2/800.css";

const COURSES = ["Easy", "Normal", "Hard", "Oni", "Edit"];
const LABEL: Record<string, string> = { Easy: "Easy", Normal: "Normal", Hard: "Hard", Oni: "Oni", Edit: "Ura" };
const SR = 22050;
type Screen = "loading" | "upload" | "cut" | "gen" | "meta" | "save";
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const ui = {
  title: $("screen-title"), restart: $<HTMLButtonElement>("restart"),
  scr: {
    loading: $("scr-loading"), upload: $("scr-upload"), cut: $("scr-cut"), gen: $("scr-gen"), meta: $("scr-meta"), save: $("scr-save"),
  } as Record<Screen, HTMLElement>,
  loadingText: $("loading-text"), bload: $("bload"),
  drop: $("drop"), file: $<HTMLInputElement>("file"), dropMain: $("drop-main"), dropSub: $("drop-sub"),
  cutPlay: $<HTMLButtonElement>("cut-play"),
  cutProgress: $("cut-progress"), cutProgressBar: $("cut-progress-bar"), cutProgressText: $("cut-progress-text"),
  overview: $<HTMLCanvasElement>("overview"), maxlen: $<HTMLSelectElement>("maxlen"),
  trimLen: $("trim-len"), trimAuto: $<HTMLButtonElement>("trim-auto"),
  toGen: $<HTMLButtonElement>("to-gen"),
  metaTitle: $<HTMLInputElement>("meta-title"), metaArtist: $<HTMLInputElement>("meta-artist"),
  genre: $<HTMLSelectElement>("genre"),
  tempoVal: $("tempo-val"), tempoEdit: $<HTMLButtonElement>("tempo-edit"), tempoEditor: $("tempo-editor"), tempoDone: $<HTMLButtonElement>("tempo-done"),
  bpm: $<HTMLInputElement>("bpm"), bpmHalf: $<HTMLButtonElement>("bpm-half"), bpmDouble: $<HTMLButtonElement>("bpm-double"), shift: $<HTMLButtonElement>("shift"),
  progress: $("progress"), progressBar: $("progress-bar"), progressText: $("progress-text"),
  courses: $("courses"),
  laneTitle: $("lane-title"), stats: $("stats"), canvas: $<HTMLCanvasElement>("canvas"),
  play: $<HTMLButtonElement>("btn-play"), seek: $<HTMLInputElement>("seek"), time: $("time-display"), dur: $("dur-display"),
  backCut: $<HTMLButtonElement>("back-cut"), toMeta: $<HTMLButtonElement>("to-meta"),
  backGen: $<HTMLButtonElement>("back-gen"), toSave: $<HTMLButtonElement>("to-save"),
  backMeta: $<HTMLButtonElement>("back-meta"), again: $<HTMLButtonElement>("again"), saveTitle: $("save-title"), saveSub: $("save-sub"), saveGenre: $("save-genre"), saveCourses: $("save-courses"),
  dlZip: $<HTMLButtonElement>("dl-zip"),
};

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const send = (m: WorkerIn, tr?: Transferable[]) => worker.postMessage(m, tr ?? []);
worker.onerror = (e) => {
  ui.loadingText.textContent = "The model failed to load. Reload the page to try again.";
  ui.stats.textContent = `Worker error: ${e.message || "see console"}`;
  console.error("[gen] worker error", e);
};

const lane = new LaneRenderer(ui.canvas);
const sfx = new SfxEngine();
let seeking = false;
const draw = (t: number) => {
  lane.draw(t);
  // while the slider is held, the time and the fill follow the thumb, not the music
  const shown = seeking ? Number(ui.seek.value) : t;
  ui.time.textContent = fmtTime(shown);
  if (!seeking) ui.seek.value = String(t);
  ui.seek.style.setProperty("--f", String(Math.min(1, Math.max(0, shown / Math.max(1e-3, Number(ui.seek.max))))));
};
const player = new DemoPlayer(draw, () => setPlaying(false), sfx);
/** stop and go back to the start: a new chart (or a new track) plays from 0:00 */
function rewind() {
  player.pause();
  setPlaying(false);
  player.seek(0);
  draw(0);
}
player.setSfxSource("pred");

let ready = false;
let busy = false;
let genres: string[] = [];

// current track
let fileName = "";
let audio: AudioBuffer | null = null;
let analysis: Extract<WorkerOut, { type: "analyzed" }> | null = null;
let trim: Trim | null = null;
let bpm = 120;
/** grid shift in beats (0, 0.5, 1, ...) set by the user */
let shift = 0;
/** what the shown charts were generated with; differs from the controls → "Regenerate" lights up */
let genKey = "";
/** levels the user picked (kept when the song is generated again) */
let pinned: Record<string, number> = {};
/** Ura: null = the model decides */
let uraChoice: boolean | null = null;
let metaInfo: MetaInfo | null = null;
/** all generated courses, placeholder header */
let tja = "";
const state = new Map<string, { level: number; notes: number; status: "pending" | "ready" | "off" }>();
let view = localStorage.getItem("gen.view") ?? "Oni";
let wavUrl = "";
let wavBlob: Blob | null = null;
let audioKey = "";

function setPlaying(on: boolean) {
  ui.play.classList.toggle("on", on);
}

// ---------- screens
let screen: Screen = "loading";

const TITLES: Record<Screen, string> = {
  loading: "Getting ready", upload: "Pick a track", cut: "Pick the part", gen: "Your chart", meta: "About the song", save: "Save",
};

function go(s: Screen) {
  if (s !== "gen" && player.playing) {
    player.pause();
    setPlaying(false);
  }
  if (s !== "cut") preview.pause();
  screen = s;
  document.body.dataset.screen = s;
  for (const [k, el] of Object.entries(ui.scr)) el.hidden = k !== s;
  ui.restart.hidden = s === "loading" || s === "upload";
  ui.title.textContent = TITLES[s];
  if (s === "cut") requestAnimationFrame(drawOverview);
  if (s === "gen") {
    // the cut or the tempo changed since the shown charts: generate them again
    if (analysis && cutKeyOf() !== genKey) void generateSong();
    requestAnimationFrame(() => { lane.resize(); draw(player.currentTime); });
  }
  if (s === "save") renderSave();
  window.scrollTo({ top: 0 });
}

/** Plain playback of the whole track on the "part" screen. */
const preview = {
  ctx: null as AudioContext | null,
  src: null as AudioBufferSourceNode | null,
  startAt: 0,
  from: 0,
  get playing() { return !!this.src; },
  time(): number {
    return this.src && this.ctx ? this.from + this.ctx.currentTime - this.startAt : this.from;
  },
  play(from: number) {
    if (!audio) return;
    this.pause();
    this.ctx ??= new AudioContext();
    void this.ctx.resume();
    const src = this.ctx.createBufferSource();
    src.buffer = audio;
    src.connect(this.ctx.destination);
    this.from = Math.max(0, Math.min(from, audio.duration));
    this.startAt = this.ctx.currentTime;
    src.start(0, this.from);
    src.onended = () => {
      if (this.src === src) { this.from = this.time(); this.src = null; ui.cutPlay.classList.remove("on"); }
    };
    this.src = src;
    ui.cutPlay.classList.add("on");
    const tick = () => {
      if (this.src !== src) return;
      drawOverview();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  },
  pause() {
    if (!this.src) return;
    const t = this.time();
    const s = this.src;
    this.src = null;
    s.onended = null;
    s.stop();
    this.from = t;
    ui.cutPlay.classList.remove("on");
  },
  seek(t: number) {
    if (this.src) this.play(t);
    else this.from = t;
    drawOverview();
  },
};

function progress(stage: string | null, f = 0) {
  if (stage === "analyze" || (stage === null && !ui.cutProgress.hidden)) {
    ui.cutProgress.hidden = stage === null;
    ui.cutProgressBar.style.width = `${Math.round(f * 100)}%`;
    ui.cutProgressText.textContent = stage ? `Listening to the track … ${Math.round(f * 100)}%` : "";
    if (stage) return;
  }
  ui.progress.hidden = stage === null;
  ui.progressBar.style.width = `${Math.round(f * 100)}%`;
  const names: Record<string, string> = {
    analyze: "Analyzing the track", mel: "Spectrogram", encode: "Listening (audio encoder)", meta: "Reading the song",
    decode: "Placing notes", load: "Loading the model",
  };
  const pend = [...state].filter(([, v]) => v.status === "pending").map(([k]) => LABEL[k]);
  const what = stage === "decode" && pend.length ? `Placing notes: ${pend[0]}` : names[stage ?? ""] ?? stage;
  ui.progressText.textContent = stage ? `${what} … ${Math.round(f * 100)}%` : "";
}

const cutKeyOf = () => (trim ? `${trim.start}:${trim.end}:${trim.fade}:${bpm}:${shift}` : "");
const markStale = () => {};

// ---------- course strip: the shown course opens into a wide card, the others stay narrow
const wheel = { track: null as HTMLDivElement | null, cards: new Map<string, HTMLDivElement>() };

void loadCustomIcons().then(() => wheel.track && renderCourses());

/** rounded star with the same dark outline as the card text */
const CHECK = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5.5 12.5l4.5 4.5 8.5-9.5" fill="none" stroke="#1d1626" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/><path d="M5.5 12.5l4.5 4.5 8.5-9.5" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const STAR = `<svg class="wstar" viewBox="-4 -4 32 32" aria-hidden="true"><path d="M12 1.8l3.05 6.4 6.95.85-5.1 4.8 1.3 6.95L12 17.4l-6.2 3.4 1.3-6.95-5.1-4.8 6.95-.85z" fill="#ffe05a" stroke="#121016" stroke-width="8" vector-effect="non-scaling-stroke" stroke-linejoin="round" paint-order="stroke"/></svg>`;

function buildWheel() {
  ui.courses.innerHTML = "";
  const track = document.createElement("div");
  track.className = "wheel-track";
  let last = 0;
  track.addEventListener("wheel", (e) => {
    e.preventDefault();
    const d = Math.abs(e.deltaY) > Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
    if (!d || performance.now() - last < 180) return;
    last = performance.now();
    stepView(d > 0 ? 1 : -1);
  }, { passive: false });
  for (const c of COURSES) {
    const card = document.createElement("div");
    card.className = "wcard";
    card.dataset.course = c;
    card.addEventListener("click", () => c !== view && setView(c));
    track.append(card);
    wheel.cards.set(c, card);
  }
  ui.courses.append(track);
  wheel.track = track;
}

function stepView(d: number) {
  const i = COURSES.indexOf(view) + d;
  if (i >= 0 && i < COURSES.length) setView(COURSES[i]);
}

function renderCourses() {
  ui.courses.hidden = !metaInfo;
  if (!wheel.track) buildWheel();
  const vi = COURSES.indexOf(view);
  for (const [i, c] of COURSES.entries()) {
    const st = state.get(c);
    const off = !st || st.status === "off";
    const card = wheel.cards.get(c)!;
    const ad = Math.abs(i - vi);
    card.className = "wcard" + (ad === 0 ? " on" : "") + (off ? " off" : "");
    card.innerHTML = "";
    const icon = document.createElement("div");
    icon.className = "wicon";
    icon.innerHTML = courseIconHtml(c);
    const name = document.createElement("div");
    name.className = "wname";
    name.textContent = LABEL[c];
    const lv = st?.level ?? metaInfo?.levels[c] ?? 5;
    const auto = metaInfo?.levels[c] === lv && !(c in pinned);
    const stars = document.createElement("div");
    stars.className = "wlevel";
    const minus = document.createElement("button");
    minus.type = "button";
    minus.textContent = "−";
    minus.title = "fewer stars";
    minus.disabled = off || lv <= 1 || ad !== 0;
    minus.addEventListener("click", (e) => { e.stopPropagation(); bumpLevel(c, lv - 1); });
    const val = document.createElement("span");
    val.className = "wstars";
    val.innerHTML = `${STAR}<span>${lv}</span>`;
    const plus = document.createElement("button");
    plus.type = "button";
    plus.textContent = "+";
    plus.title = "more stars";
    plus.disabled = off || lv >= 10 || ad !== 0;
    plus.addEventListener("click", (e) => { e.stopPropagation(); bumpLevel(c, lv + 1); });
    stars.append(minus, val, plus);
    const s = document.createElement("div");
    s.className = "wstate" + (st?.status === "pending" ? " busy" : "");
    s.textContent = off ? "off" : st.status === "pending" ? "generating…" : `${st.notes} notes`;
    if (auto && !off && st.status !== "pending") {
      const tag = document.createElement("span");
      tag.className = "wauto";
      tag.textContent = "auto";
      tag.title = "stars picked by the model";
      s.append(tag);
    }
    const info = document.createElement("div");
    info.className = "winfo";
    info.append(name, stars, s);
    card.append(icon, info);
    if (c === "Edit") {
      const lab = document.createElement("label");
      lab.className = "wura";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      const want = uraWant ?? !off;
      cb.checked = want;
      cb.disabled = ad !== 0;
      cb.addEventListener("click", (e) => e.stopPropagation());
      cb.addEventListener("change", () => toggleUra(cb.checked));
      const box = document.createElement("span");
      box.className = "wcheck";
      box.innerHTML = CHECK;
      lab.append(cb, box, !want ? (uraChoice === null ? "add Ura (auto: none)" : "add Ura") : uraChoice === null ? "Ura on (auto)" : "Ura on");
      lab.title = metaInfo ? `the model gives this song an Ura with p = ${metaInfo.ura.toFixed(2)}` : "";
      lab.addEventListener("click", (e) => e.stopPropagation());
      info.append(lab);
    }
  }
}

function setView(c: string) {
  view = c;
  localStorage.setItem("gen.view", c);
  renderCourses();
  void show();
}

/** + and − only change the number; the chart is generated once the clicks have stopped for a while */
const LEVEL_WAIT = 1500;
const levelTimers = new Map<string, number>();

function bumpLevel(c: string, lv: number) {
  pinned[c] = lv;
  const st = state.get(c);
  if (st) st.level = lv;
  renderCourses();
  clearTimeout(levelTimers.get(c));
  levelTimers.set(c, window.setTimeout(() => {
    levelTimers.delete(c);
    if (state.get(c) && pinned[c] === lv) setLevel(c, lv);
  }, LEVEL_WAIT));
}

/** star changes made while something is generating: applied when it is done */
const queued = new Set<string>();

function setLevel(c: string, lv: number) {
  pinned[c] = lv;
  const st = state.get(c);
  if (!st) return renderCourses();
  if (busy) {
    queued.add(c);
    st.level = lv;
    return renderCourses();
  }
  // this course and the easier ones generated from it
  const chain = { Oni: ["Oni", "Hard", "Normal", "Easy"], Hard: ["Hard", "Normal", "Easy"], Normal: ["Normal", "Easy"], Easy: ["Easy"], Edit: ["Edit"] }[c] ?? [c];
  for (const k of chain) {
    const s = state.get(k);
    if (s && s.status !== "off") s.status = "pending";
  }
  st.level = lv;
  busy = true;
  renderCourses();
  progress("decode", 0);
  rewind();
  send({ type: "regen", course: c, level: lv, levels: Object.fromEntries([...state].map(([k, v]) => [k, v.level])) });
}

/** the Ura box is shown as clicked at once; adding or dropping Ura waits like the stars do */
let uraWant: boolean | null = null;
let uraTimer = 0;

function toggleUra(on: boolean) {
  uraWant = on;
  renderCourses();
  clearTimeout(uraTimer);
  uraTimer = window.setTimeout(() => {
    const want = uraWant;
    uraWant = null;
    const isOn = state.get("Edit")?.status !== "off" && state.has("Edit");
    if (want !== null && want !== isOn) setUra(want);
    else renderCourses();
  }, LEVEL_WAIT);
}

function setUra(on: boolean) {
  uraChoice = on;
  if (busy) return renderCourses();
  state.set("Edit", { level: pinned.Edit ?? metaInfo?.levels.Edit ?? 9, notes: 0, status: on ? "pending" : "off" });
  busy = on;
  renderCourses();
  if (on) progress("decode", 0);
  rewind();
  send({ type: "ura", on, level: pinned.Edit ?? metaInfo?.levels.Edit ?? null });
}

function fillGenres(auto: string | null) {
  const keep = ui.genre.value;
  ui.genre.innerHTML = "";
  const a = document.createElement("option");
  a.value = "";
  a.textContent = auto ? `${auto} (auto)` : "auto";
  ui.genre.append(a);
  for (const g of genres) {
    const o = document.createElement("option");
    o.value = g;
    o.textContent = g;
    ui.genre.append(o);
  }
  ui.genre.value = keep && genres.includes(keep) ? keep : "";
}

worker.onmessage = (ev: MessageEvent<WorkerOut>) => {
  const m = ev.data;
  if (m.type === "ready") {
    ready = true;
    genres = m.meta.genres;
    fillGenres(null);
    console.info(`[gen] model ready · ${m.backend}`);
    if (screen === "loading") go(audio ? "cut" : "upload");
    if (audio && !analysis) void analyze();
  } else if (m.type === "progress" && (m.stage === "model" || m.stage === "start")) {
    // the loading screen: the balloon fills as the model downloads
    const pct = Math.round(m.f * 100);
    ui.bload.style.setProperty("--p", String(m.f));
    ui.bload.setAttribute("aria-valuenow", String(pct));
    ui.loadingText.textContent = m.stage === "start" ? "Starting the model…" : `Loading the model… ${pct}%`;
  } else if (m.type === "progress") {
    progress(m.stage, m.f);
  } else if (m.type === "analyzed") {
    analysis = m;
    wv = { a: 0, b: m.duration };
    bpm = Math.round((m.varying ?? m.tempo.bpm) * 100) / 100;
    shift = 0;
    ui.shift.textContent = shiftLabel();
    ui.bpm.value = String(bpm);
    setTrim(m.trim);
    preview.seek(m.trim.start);
    ui.toGen.disabled = false;
    progress(null);
    sections = m.sections;
    detected = bpm;
    renderTempo();
    busy = false;
  } else if (m.type === "meta") {
    metaInfo = m.info;
    fillGenres(m.info.genre);
    const withUra = uraChoice ?? m.info.ura > 0.5;
    state.clear();
    for (const c of COURSES) {
      const on = c !== "Edit" || withUra;
      state.set(c, { level: m.info.levels[c], notes: 0, status: on ? "pending" : "off" });
    }
    renderCourses();
    console.info("[gen] song meta", JSON.stringify(m.info));
  } else if (m.type === "chart") {
    tja = m.tja;
    const st = state.get(m.course);
    if (st && m.level) Object.assign(st, { level: m.level, notes: m.notes, status: "ready" });
    renderCourses();
    console.info(`[gen] ${m.course} ★${m.level}: ${m.notes} notes in ${(m.ms / 1000).toFixed(1)} s`);
    if (m.course === view || state.get(view)?.status !== "ready" || m.course === "Edit") void show();
  } else if (m.type === "done") {
    busy = false;
    progress(null);
    ui.toMeta.disabled = !tja;
    // the hardest queued course first: its regeneration also redoes the easier ones
    const next = ["Edit", "Oni", "Hard", "Normal", "Easy"].find((k) => queued.has(k));
    if (next) {
      queued.delete(next);
      if (next !== "Edit") for (const k of ["Hard", "Normal", "Easy"]) if (["Oni", "Hard", "Normal", "Easy"].indexOf(k) > ["Oni", "Hard", "Normal", "Easy"].indexOf(next)) queued.delete(k);
      setLevel(next, pinned[next]);
    }
  } else if (m.type === "export") {
    void saveZip(m.tja);
  } else if (m.type === "error") {
    busy = false;
    progress(null);
    if (screen === "loading") ui.loadingText.textContent = `The model failed to load: ${m.message}`;
    ui.stats.textContent = `Error: ${m.message}`;
    console.error(m.message);
  }
};

// ---------- loading a file
async function loadFile(f: File) {
  player.pause();
  setPlaying(false);
  preview.pause();
  preview.from = 0;
  fileName = f.name.replace(/\.[^.]+$/, "");
  ui.dropMain.textContent = f.name;
  ui.drop.classList.add("loaded");
  ui.dropSub.textContent = "decoding…";
  const buf = await f.arrayBuffer();
  // decode at 44.1 kHz whatever the output device runs at (192 kHz devices would make 4x larger WAVs)
  const ctx = new AudioContext({ sampleRate: 44100 });
  try {
    audio = await ctx.decodeAudioData(buf);
  } catch {
    ui.dropSub.textContent = "could not decode this file";
    return;
  } finally {
    void ctx.close();
  }
  resetDrop();
  const guess = guessMeta(fileName);
  ui.metaTitle.value = guess.title;
  ui.metaArtist.value = guess.artist;
  ui.genre.value = "";
  ui.tempoEditor.hidden = true;
  ui.tempoEdit.hidden = false;
  ui.toGen.disabled = true;
  ui.toMeta.disabled = true;
  trim = null;
  analysis = null;
  metaInfo = null;
  pinned = {};
  queued.clear();
  uraChoice = null;
  tja = "";
  state.clear();
  genKey = "";
  audioKey = "";
  renderCourses();
  drawOverview();
  if (ready) {
    go("cut");
    void analyze();
  }
}

function resetDrop() {
  ui.drop.classList.remove("loaded");
  ui.dropMain.textContent = "Drop your track here";
  ui.dropSub.innerHTML = 'or <span class="link-like">click to browse</span>';
  ui.file.value = "";
}

/** back to the first step; the model stays loaded */
function restart() {
  for (const t of levelTimers.values()) clearTimeout(t);
  clearTimeout(uraTimer);
  uraWant = null;
  levelTimers.clear();
  rewind();
  preview.pause();
  busy = false;
  audio = null;
  analysis = null;
  trim = null;
  tja = "";
  state.clear();
  metaInfo = null;
  genKey = "";
  progress(null);
  ui.progress.hidden = true;
  ui.cutProgress.hidden = true;
  resetDrop();
  go("upload");
}

async function mono22k(b: AudioBuffer): Promise<Float32Array> {
  const off = new OfflineAudioContext(1, Math.ceil(b.duration * SR), SR);
  const src = off.createBufferSource();
  src.buffer = b;
  src.connect(off.destination);
  src.start();
  const r = await off.startRendering();
  return r.getChannelData(0).slice();
}

async function analyze() {
  if (!audio) return;
  busy = true;
  ui.toGen.disabled = true;
  progress("analyze", 0);
  const y = await mono22k(audio);
  send({ type: "analyze", y, maxLen: Number(ui.maxlen.value) }, [y.buffer]);
}

// ---------- trim
/** beat times: every bar line split into four */
function beatTimes(): number[] {
  if (!analysis) return [];
  const bars = analysis.bars, out: number[] = [];
  for (let i = 0; i < bars.length; i++) {
    const next = bars[i + 1] ?? bars[i] + 240 / bpm;
    for (let k = 0; k < 4; k++) out.push(bars[i] + ((next - bars[i]) * k) / 4);
  }
  return out;
}

function snapToBeat(t: number): number {
  let best = t, dist = Infinity;
  for (const b of beatTimes()) if (Math.abs(b - t) < dist) [best, dist] = [b, Math.abs(b - t)];
  return best;
}

function setTrim(t: Trim) {
  trim = { ...t };
  const d = analysis?.duration ?? 1;
  void d;
  ui.trimLen.textContent = fmtTime(trim.end - trim.start);
  drawOverview();
  markStale();
}

function onTrimInput(s0: number, e0: number) {
  if (!analysis || !trim) return;
  let s = snapToBeat(s0);
  let e = snapToBeat(e0);
  const bar = 240 / bpm;
  if (e - s < 4 * bar) e = s + 4 * bar;
  e = Math.min(e, analysis.duration);
  s = Math.max(0, Math.min(s, e - bar));
  // a cut that stops before the end of the track rings out over a bar
  setTrim({ start: s, end: e, fade: analysis.duration - e > 1 ? Math.min(bar, 2.5) : 0 });
}

/** BPM per section when the tempo changes, and the tempo the analysis found */
let sections: number[] | null = null;
let detected = 0;

/** the tempo line: one number, or the range of a song whose tempo changes (while the found tempo is kept) */
function renderTempo() {
  let t = `${Math.round(bpm * 10) / 10} BPM`;
  if (sections && bpm === detected) t = `${Math.round(Math.min(...sections))}–${Math.round(Math.max(...sections))} BPM`;
  if (shift) t += ` · notes shifted ${shiftLabel().replace(/^Shifted /, "")}`;
  ui.tempoVal.textContent = t;
}

function shiftLabel(): string {
  if (!shift) return "Shift notes";
  const whole = Math.floor(shift), half = shift % 1 ? "½" : "";
  return `Shifted ${whole ? whole : ""}${half} beat${shift > 1 ? "s" : ""}`;
}

/** the waveform's visible span (wheel zooms, shift+wheel or a sideways scroll pans) */
let wv = { a: 0, b: 1 };
/** height of the scroll strip at the bottom of a zoomed waveform */
const SCROLL_H = 8;

/** RMS level of the track, 100 per second, for the waveform at any zoom */
let env: { of: AudioBuffer; v: Float32Array; max: number } | null = null;
const ENV_RATE = 100;

function levels(): { v: Float32Array; max: number } | null {
  if (!audio) return null;
  if (env?.of === audio) return env;
  const sr = audio.sampleRate, hop = Math.round(sr / ENV_RATE);
  const chans = Array.from({ length: Math.min(2, audio.numberOfChannels) }, (_, c) => audio!.getChannelData(c));
  const v = new Float32Array(Math.ceil(chans[0].length / hop));
  for (let i = 0; i < v.length; i++) {
    let sq = 0;
    const a = i * hop, b = Math.min(chans[0].length, a + hop);
    for (const ch of chans) for (let j = a; j < b; j++) sq += ch[j] * ch[j];
    v[i] = Math.sqrt(sq / Math.max(1, (b - a) * chans.length));
  }
  let max = 1e-6;
  for (const x of v) max = Math.max(max, x);
  env = { of: audio, v, max };
  return env;
}

function drawOverview() {
  const c = ui.overview;
  const r = c.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  c.width = Math.floor(r.width * dpr);
  c.height = Math.floor(r.height * dpr);
  const g = c.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, r.width, r.height);
  const L = levels();
  if (!analysis || !L) return;
  const lv = L.v;
  const d = analysis.duration;
  const { a: va, b: vb } = wv;
  const x = (t: number) => ((t - va) / (vb - va)) * r.width;
  const H = r.height, base = H - 6, top = 30;
  // level in dB, the loudest moment of the track at the top, 30 dB below it at the bottom
  const db = (v: number) => Math.max(0.02, Math.min(1, (20 * Math.log10((v + 1e-9) / L.max) + 30) / 30));
  // fade gain at time t (the export's curve: (1 - x)^2 over the fade)
  const gain = (t: number) => {
    if (!trim || t <= trim.end || !trim.fade) return 1;
    const f = (t - trim.end) / trim.fade;
    return f >= 1 ? 0 : (1 - f) * (1 - f);
  };
  // beat ticks when zoomed in far enough to tell them apart
  const pxPerBeat = (60 / bpm / (vb - va)) * r.width;
  if (pxPerBeat > 7) {
    const bars = new Set(analysis.bars.map((b) => b.toFixed(3)));
    for (const b of beatTimes()) {
      if (b < va || b > vb) continue;
      g.fillStyle = bars.has(b.toFixed(3)) ? "#00000030" : "#00000014";
      g.fillRect(x(b) - 0.5, top - 4, 1, base - top + 4);
    }
  }
  for (let px = 0; px < r.width; px += 2) {
    const t0 = va + (px / r.width) * (vb - va), t1 = va + ((px + 2) / r.width) * (vb - va);
    let m = 0;
    for (let i = Math.floor(t0 * ENV_RATE); i <= Math.min(lv.length - 1, Math.floor(t1 * ENV_RATE)); i++) m = Math.max(m, lv[i]);
    const t = (t0 + t1) / 2;
    const inside = !!trim && t >= trim.start && t <= trim.end + trim.fade;
    const inFade = !!trim && t > trim.end && t <= trim.end + trim.fade;
    const h = db(m) * (base - top) * (inside ? gain(t) : 1);
    g.fillStyle = inFade ? "#e0b54f" : inside ? "#c9a64a" : "#4a4255";
    g.fillRect(px, base - h, 1.5, h);
    // what the fade takes away, as a ghost
    if (inFade) {
      g.fillStyle = "#4a425544";
      const full = db(m) * (base - top);
      g.fillRect(px, base - full, 1.5, full - h);
    }
  }
  if (trim) {
    // fade: its curve, from full at the end of the part to silence
    if (trim.fade > 0) {
      g.strokeStyle = "#b9822a";
      g.lineWidth = 2;
      g.setLineDash([5, 4]);
      g.beginPath();
      for (let k = 0; k <= 24; k++) {
        const t = trim.end + (trim.fade * k) / 24;
        const y = base - gain(t) * (base - top);
        if (k) g.lineTo(x(t), y);
        else g.moveTo(x(t), y);
      }
      g.stroke();
      g.setLineDash([]);
    }
    for (const e of [trim.start, trim.end]) {
      g.fillStyle = "#f7c531";
      g.fillRect(x(e) - 1.5, 0, 3, H);
      g.beginPath();
      g.roundRect(x(e) - 6, H / 2 - 16, 12, 32, 5);
      g.fill();
      g.fillStyle = "#6b5414";
      g.fillRect(x(e) - 2.5, H / 2 - 7, 1.5, 14);
      g.fillRect(x(e) + 1, H / 2 - 7, 1.5, 14);
    }
  }
  const pt = preview.time();
  if (pt > 0) {
    g.fillStyle = "#fff";
    g.fillRect(x(pt) - 1, 0, 2, H);
  }
  const tag = (label: string, cx: number, y: number, bg: string, fg: string) => {
    if (cx < -2 || cx > r.width + 2) return; // out of the zoomed view
    g.font = "800 13px 'Baloo 2', sans-serif";
    const tw = g.measureText(label).width + 12;
    const tx = Math.max(2, Math.min(r.width - tw - 2, cx - tw / 2));
    g.fillStyle = "#1d1626";
    g.beginPath();
    g.roundRect(tx - 2, y - 2, tw + 4, 22, 8);
    g.fill();
    g.fillStyle = bg;
    g.beginPath();
    g.roundRect(tx, y, tw, 18, 6);
    g.fill();
    g.fillStyle = fg;
    g.textBaseline = "middle";
    g.fillText(label, tx + 6, y + 10);
  };
  if (trim) {
    tag(fmtTime(trim.start), x(trim.start), 6, "#f7c531", "#1d1626");
    tag(fmtTime(trim.end), x(trim.end), 6, "#f7c531", "#1d1626");
    if (trim.fade > 0 && x(trim.end + trim.fade) - x(trim.end) > 20) tag("fade", x(trim.end) + 30, 30, "#fff3d6", "#8a5a00");
  }
  if (preview.playing || pt > 0.01) tag(fmtTime(pt), x(pt), H - 26, "#fff", "#1d1626");
  // where the view is in the whole track, when zoomed
  if (vb - va < d - 0.01) {
    g.fillStyle = "#1d162633";
    g.fillRect(0, H - SCROLL_H, r.width, SCROLL_H);
    g.fillStyle = "#1d1626";
    g.beginPath();
    g.roundRect((va / d) * r.width, H - SCROLL_H, Math.max(12, ((vb - va) / d) * r.width), SCROLL_H, SCROLL_H / 2);
    g.fill();
  }
}

// ---------- generation and playback
/** the cut as float channels, loudness-matched */
function cutPcm(b: AudioBuffer, t: Trim): Float32Array[] {
  const chans = Array.from({ length: Math.min(2, b.numberOfChannels) }, (_, c) => cutAudio(b.getChannelData(c), b.sampleRate, t));
  const n = chans[0].length, nc = chans.length;
  // loudness: bring the cut to the same RMS (about -13 dBFS) without clipping, so every exported
  // song sits at the same level next to the hit sounds (SONGVOL stays 100)
  let sq = 0, peak = 1e-6;
  for (const ch of chans) for (let i = 0; i < n; i++) {
    sq += ch[i] * ch[i];
    peak = Math.max(peak, Math.abs(ch[i]));
  }
  const rms = Math.sqrt(sq / Math.max(1, n * nc));
  const gain = rms > 1e-4 ? Math.min(0.22 / rms, 0.98 / peak) : 1;
  for (const ch of chans) for (let i = 0; i < n; i++) ch[i] *= gain;
  return chans;
}

function wav(b: AudioBuffer, t: Trim): Blob {
  const chans = cutPcm(b, t);
  const n = chans[0].length, nc = chans.length;
  const buf = new ArrayBuffer(44 + n * nc * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  str(0, "RIFF");
  v.setUint32(4, 36 + n * nc * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, nc, true);
  v.setUint32(24, b.sampleRate, true);
  v.setUint32(28, b.sampleRate * nc * 2, true);
  v.setUint16(32, nc * 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, n * nc * 2, true);
  let o = 44;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < nc; c++) {
      const s = Math.max(-1, Math.min(1, chans[c][i]));
      v.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      o += 2;
    }
  }
  return new Blob([buf], { type: "audio/wav" });
}

/** Every course from scratch with the current cut, tempo and grid (levels the user picked stay). */
async function generateSong() {
  if (!audio || !analysis || !trim) return;
  genKey = cutKeyOf();
  markStale();
  busy = true;
  progress("mel", 0);
  rewind();
  send({ type: "song", trim, bpm, shift, pinned, ura: uraChoice });
}

async function show() {
  if (!tja || !audio || !trim) return;
  const t = player.currentTime;
  const wasPlaying = player.playing;
  if (audioKey !== genKey || !wavUrl) {
    if (wavUrl) URL.revokeObjectURL(wavUrl);
    wavBlob = wav(audio, trim);
    wavUrl = URL.createObjectURL(wavBlob);
    audioKey = genKey;
    await player.loadAudio(wavUrl, (d) => {
      ui.seek.max = String(d || 1);
      ui.dur.textContent = fmtTime(d);
    });
  }
  const song = parseTja(tja);
  const c = song.courses.get(view);
  lane.setBpm(song.bpm);
  lane.setChart(c?.events ?? [], c?.bars ?? [], song.offsetSec);
  player.setOffset(song.offsetSec);
  player.setNoteStreams([], sfxNotes(c?.events ?? [], song.bpm));
  const st = state.get(view);
  ui.laneTitle.textContent = `${LABEL[view]}` + (st && st.status !== "off" ? ` ★${st.level}` : "");
  ui.stats.textContent = c ? stats(c.events) : st?.status === "pending" ? "generating…" : "this difficulty is off";
  ui.play.disabled = false;
  player.seek(t);
  if (wasPlaying) await player.play();
  else draw(player.currentTime);
}

/** "Artist - Title" file names are common; anything else is taken as the title. */
function guessMeta(name: string): { title: string; artist: string } {
  const clean = name.replace(/_/g, " ").trim();
  const m = clean.match(/^(.+?)\s+[-–—]\s+(.+)$/);
  return m ? { artist: m[1].trim(), title: m[2].trim() } : { title: clean, artist: "" };
}

const meta = () => ({ title: ui.metaTitle.value.trim() || fileName, artist: ui.metaArtist.value.trim() });

/** Base name for the downloaded files: "Artist - Title", without characters file systems reject. */
function baseName(): string {
  const { title, artist } = meta();
  const s = (artist ? `${artist} - ${title}` : title).replace(/[\\/:*?"<>|\x00-\x1f]/g, "_").trim();
  return s || "chart";
}

/** the last screen: the song as it will show up in the game */
function renderSave() {
  const { title, artist } = meta();
  ui.saveTitle.textContent = title;
  const genre = (ui.genre.selectedOptions[0]?.textContent ?? "").replace(/\s*\(auto\)$/, "");
  ui.saveSub.textContent = artist;
  ui.saveGenre.textContent = genre;
  ui.saveCourses.innerHTML = "";
  for (const c of COURSES) {
    const st = state.get(c);
    if (!st || st.status === "off") continue;
    const el = document.createElement("div");
    el.className = "scourse";
    el.dataset.course = c;
    el.innerHTML = `<div class="wicon">${courseIconHtml(c)}</div><div class="wname">${LABEL[c]}</div><div class="wstars">${STAR}<span>${st.level}</span></div>`;
    ui.saveCourses.append(el);
  }
}

/** one archive with the chart and its audio as Ogg Vorbis, side by side */
async function saveZip(chart: string) {
  if (!audio || !trim) return;
  const b = baseName();
  ui.dlZip.disabled = true;
  const label = ui.dlZip.textContent;
  try {
    const ogg = await encodeOgg(cutPcm(audio, trim), audio.sampleRate, (f) => (ui.dlZip.textContent = `Packing … ${Math.round(f * 100)}%`));
    download(`${b}.zip`, await zip([{ name: `${b}.tja`, data: chart }, { name: `${b}.ogg`, data: ogg }]));
  } finally {
    ui.dlZip.textContent = label;
    ui.dlZip.disabled = false;
  }
}

function download(name: string, blob: Blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

async function togglePlay() {
  if (ui.play.disabled) return;
  if (player.playing) {
    player.pause();
    setPlaying(false);
  } else {
    setPlaying(true);
    await player.play();
  }
}

// ---------- wiring
ui.file.addEventListener("change", () => ui.file.files?.[0] && void loadFile(ui.file.files[0]));
ui.drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  ui.drop.classList.add("over");
});
ui.drop.addEventListener("dragleave", () => ui.drop.classList.remove("over"));
ui.drop.addEventListener("drop", (e) => {
  e.preventDefault();
  ui.drop.classList.remove("over");
  const f = e.dataTransfer?.files?.[0];
  if (f) void loadFile(f);
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

ui.trimAuto.addEventListener("click", () => analysis && setTrim(analysis.trim));
ui.maxlen.addEventListener("change", () => {
  if (audio && !busy) {
    analysis = null;
    void analyze();
  }
});
// waveform: drag an edge of the cut, or click to listen from there; the strip at the bottom scrolls a zoomed view
let dragging: "start" | "end" | "scroll" | null = null;
let scrollFrom = { x: 0, a: 0 };
const zoomed = () => !!analysis && wv.b - wv.a < analysis.duration - 0.01;
const onScrollStrip = (e: PointerEvent) => {
  const r = ui.overview.getBoundingClientRect();
  return zoomed() && e.clientY >= r.bottom - SCROLL_H - 8;
};
/** move the view so it starts at a, kept inside the track */
const scrollTo = (a: number) => {
  if (!analysis) return;
  const span = wv.b - wv.a;
  a = Math.max(0, Math.min(analysis.duration - span, a));
  wv = { a, b: a + span };
  drawOverview();
};
const timeAtX = (clientX: number) => {
  const r = ui.overview.getBoundingClientRect();
  return wv.a + Math.max(0, Math.min(1, (clientX - r.left) / r.width)) * (wv.b - wv.a);
};
const pxOf = (t: number) => {
  const r = ui.overview.getBoundingClientRect();
  return ((t - wv.a) / (wv.b - wv.a)) * r.width + r.left;
};
ui.overview.addEventListener("pointerdown", (e) => {
  if (!analysis || !trim) return;
  if (onScrollStrip(e)) {
    const r = ui.overview.getBoundingClientRect(), d = analysis.duration;
    const t = ((e.clientX - r.left) / r.width) * d;
    // a click off the thumb brings that place to the middle of the view, then the drag carries on from there
    if (t < wv.a || t > wv.b) scrollTo(t - (wv.b - wv.a) / 2);
    dragging = "scroll";
    scrollFrom = { x: e.clientX, a: wv.a };
    ui.overview.setPointerCapture(e.pointerId);
    return;
  }
  const ds = Math.abs(e.clientX - pxOf(trim.start)), de = Math.abs(e.clientX - pxOf(trim.end));
  if (Math.min(ds, de) <= 12) {
    dragging = ds <= de ? "start" : "end";
    ui.overview.setPointerCapture(e.pointerId);
  } else {
    preview.seek(timeAtX(e.clientX));
    if (!preview.playing) preview.play(timeAtX(e.clientX));
  }
});
ui.overview.addEventListener("pointermove", (e) => {
  if (!trim || !analysis) return;
  if (dragging === "scroll") {
    const r = ui.overview.getBoundingClientRect();
    scrollTo(scrollFrom.a + ((e.clientX - scrollFrom.x) / r.width) * analysis.duration);
    return;
  }
  if (dragging) {
    const t = timeAtX(e.clientX);
    if (dragging === "start") onTrimInput(Math.min(t, trim.end), trim.end);
    else onTrimInput(trim.start, Math.max(t, trim.start));
    return;
  }
  const near = Math.min(Math.abs(e.clientX - pxOf(trim.start)), Math.abs(e.clientX - pxOf(trim.end))) <= 12;
  ui.overview.style.cursor = onScrollStrip(e) ? "grab" : near ? "ew-resize" : "pointer";
});
ui.overview.addEventListener("pointerup", () => {
  if (dragging === "start" && trim) preview.seek(trim.start);
  dragging = null;
});
ui.overview.addEventListener(
  "wheel",
  (e) => {
    if (!analysis) return;
    e.preventDefault();
    const d = analysis.duration, span = wv.b - wv.a;
    const sideways = e.shiftKey ? e.deltaY : e.deltaX;
    if (Math.abs(sideways) > Math.abs(e.shiftKey ? 0 : e.deltaY)) {
      // pan
      const dt = (sideways / ui.overview.getBoundingClientRect().width) * span;
      const a = Math.max(0, Math.min(d - span, wv.a + dt));
      wv = { a, b: a + span };
    } else {
      // zoom about the pointer
      const t = timeAtX(e.clientX);
      const ns = Math.max(4, Math.min(d, span * Math.exp(e.deltaY * 0.0015)));
      const f = (t - wv.a) / span;
      let a = t - f * ns;
      a = Math.max(0, Math.min(d - ns, a));
      wv = { a, b: a + ns };
    }
    drawOverview();
  },
  { passive: false },
);
ui.cutPlay.addEventListener("click", () => {
  if (preview.playing) preview.pause();
  else preview.play(trim && (preview.from < trim.start || preview.from >= trim.end) ? trim.start : preview.from);
});

ui.toGen.addEventListener("click", () => go("gen"));
ui.backCut.addEventListener("click", () => go("cut"));
ui.toMeta.addEventListener("click", () => go("meta"));
ui.backGen.addEventListener("click", () => go("gen"));
ui.toSave.addEventListener("click", () => go("save"));
ui.backMeta.addEventListener("click", () => go("meta"));
ui.again.addEventListener("click", restart);
ui.restart.addEventListener("click", restart);

const setBpm = (v: number) => {
  if (!Number.isFinite(v) || v < 40 || v > 400) return;
  bpm = Math.round(v * 100) / 100;
  ui.bpm.value = String(bpm);
  renderTempo();
  markStale();
};
ui.bpm.addEventListener("change", () => setBpm(Number(ui.bpm.value)));
ui.bpmHalf.addEventListener("click", () => setBpm(bpm / 2));
ui.bpmDouble.addEventListener("click", () => setBpm(bpm * 2));
ui.shift.addEventListener("click", () => {
  shift = (shift + 0.5) % 4;
  ui.shift.textContent = shiftLabel();
  renderTempo();
});
ui.tempoEdit.addEventListener("click", () => {
  ui.tempoEditor.hidden = false;
  ui.tempoEdit.hidden = true;
  ui.bpm.focus();
  ui.bpm.select();
});
ui.tempoDone.addEventListener("click", () => {
  setBpm(Number(ui.bpm.value));
  ui.tempoEditor.hidden = true;
  ui.tempoEdit.hidden = false;
});

ui.play.addEventListener("click", () => void togglePlay());
// dragging the slider pauses the music; it plays on from the new place on release, if it was playing
let resumeAfterScrub = false;
ui.seek.addEventListener("pointerdown", () => {
  seeking = true;
  resumeAfterScrub = player.playing;
  if (resumeAfterScrub) player.pause();
});
const endScrub = () => {
  if (!seeking) return;
  seeking = false;
  player.seek(Number(ui.seek.value));
  if (resumeAfterScrub) void player.play();
  resumeAfterScrub = false;
};
window.addEventListener("pointerup", endScrub);
window.addEventListener("pointercancel", endScrub);
ui.seek.addEventListener("input", () => {
  player.seek(Number(ui.seek.value));
  draw(Number(ui.seek.value));
});
ui.seek.addEventListener("change", endScrub);
player.setMusicVolume(0.6);
sfx.setVolume(0.9);
ui.dlZip.addEventListener("click", () => {
  const { title, artist } = meta();
  send({ type: "export", head: { title, subtitle: artist || undefined, genre: ui.genre.value || metaInfo?.genre, wave: `${baseName()}.ogg` } });
});

window.addEventListener("keydown", (ev) => {
  if (ev.target instanceof HTMLSelectElement || (ev.target instanceof HTMLInputElement && ev.target.type !== "range")) return;
  if (screen === "cut" && ev.code === "Space") {
    ev.preventDefault();
    ui.cutPlay.click();
  } else if (screen === "gen") {
    if (ev.code === "Space") {
      ev.preventDefault();
      void togglePlay();
    } else if (ev.code === "ArrowLeft" || ev.code === "ArrowRight") {
      ev.preventDefault();
      player.seek(player.currentTime + (ev.code === "ArrowLeft" ? -5 : 5));
    } else if (/^Digit[1-5]$/.test(ev.code)) {
      setView(COURSES[Number(ev.code.slice(5)) - 1]);
    }
  }
});
const resize = () => {
  lane.resize();
  drawOverview();
  draw(player.currentTime);
};
window.addEventListener("resize", resize);
resize();
send({ type: "init", base: new URL("model/", document.baseURI).href, backend: new URLSearchParams(location.search).get("backend") });

// ?src=<url>: load a track by URL (e.g. /api/audio/... from the local dataset server)
const srcParam = new URLSearchParams(location.search).get("src");
if (srcParam) {
  void fetch(srcParam)
    .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then((b) => loadFile(new File([b], decodeURIComponent(srcParam.split("/").pop() || "track"))))
    .catch((e) => (ui.dropSub.textContent = `could not load ${srcParam}: ${e}`));
}
