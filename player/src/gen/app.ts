import { DemoPlayer, SfxEngine, fmtTime } from "../demoPlayer";
import { LaneRenderer } from "../laneRenderer";
import { sfxNotes, stats } from "../sfx";
import { parseTja } from "../tjaParser";
import { cutAudio, type Trim } from "./trim.ts";
import type { WorkerIn, WorkerOut } from "./worker.ts";

const COURSES = ["Easy", "Normal", "Hard", "Oni"];
const SR = 22050;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const ui = {
  courseSeg: $("course-seg"), level: $<HTMLSelectElement>("level"), backend: $("backend"),
  drop: $("drop"), file: $<HTMLInputElement>("file"), dropMain: $("drop-main"), dropSub: $("drop-sub"),
  trackPanel: $("track-panel"), trackName: $("track-name"), trackInfo: $("track-info"),
  bpm: $<HTMLInputElement>("bpm"), bpmHalf: $<HTMLButtonElement>("bpm-half"), bpmDouble: $<HTMLButtonElement>("bpm-double"), shift: $<HTMLButtonElement>("shift"),
  overview: $<HTMLCanvasElement>("overview"), maxlen: $<HTMLSelectElement>("maxlen"),
  trimStart: $<HTMLInputElement>("trim-start"), trimEnd: $<HTMLInputElement>("trim-end"),
  trimStartV: $("trim-start-v"), trimEndV: $("trim-end-v"), trimAuto: $<HTMLButtonElement>("trim-auto"),
  gen: $<HTMLButtonElement>("btn-gen"), progress: $("progress"), progressBar: $("progress-bar"), progressText: $("progress-text"),
  laneTitle: $("lane-title"), stats: $("stats"), canvas: $<HTMLCanvasElement>("canvas"),
  play: $<HTMLButtonElement>("btn-play"), seek: $<HTMLInputElement>("seek"), time: $("time-display"), dur: $("dur-display"),
  volMusic: $<HTMLInputElement>("vol-music"), volSfx: $<HTMLInputElement>("vol-sfx"),
  dlTja: $<HTMLButtonElement>("dl-tja"), dlWav: $<HTMLButtonElement>("dl-wav"),
};

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const send = (m: WorkerIn, tr?: Transferable[]) => worker.postMessage(m, tr ?? []);
worker.onerror = (e) => {
  ui.backend.textContent = "model failed to load";
  ui.stats.textContent = `Worker error: ${e.message || "see console"}`;
  console.error("[gen] worker error", e);
};

const lane = new LaneRenderer(ui.canvas);
const sfx = new SfxEngine();
let seeking = false;
const draw = (t: number) => {
  lane.draw(t);
  ui.time.textContent = fmtTime(t);
  if (!seeking) ui.seek.value = String(t);
};
const player = new DemoPlayer(draw, () => setPlaying(false), sfx);
player.setSfxSource("pred");

let levels: Record<string, { default: number; min: number; max: number }> = {};
let course = localStorage.getItem("gen.course") ?? "Oni";
let ready = false;
let busy = false;

// current track
let fileName = "";
let audio: AudioBuffer | null = null;
let analysis: Extract<WorkerOut, { type: "analyzed" }> | null = null;
let trim: Trim | null = null;
let bpm = 120;
/** grid shift in beats (0, 0.5, 1, ...) set by the user */
let shift = 0;
/** generated charts of the current cut: key = course:level */
const charts = new Map<string, string>();
let cutKey = "";
let wavUrl = "";
let wavBlob: Blob | null = null;
let shownKey = "";

function setPlaying(on: boolean) {
  ui.play.textContent = on ? "❚❚" : "▶";
  ui.play.classList.toggle("on", on);
}

function markCourse() {
  ui.courseSeg.querySelectorAll<HTMLButtonElement>("button[data-course]").forEach((b) => b.classList.toggle("on", b.dataset.course === course));
  const lv = levels[course];
  ui.level.innerHTML = "";
  if (!lv) return;
  const saved = Number(localStorage.getItem(`gen.level.${course}`) ?? lv.default);
  for (let l = Math.max(1, lv.min); l <= Math.min(10, lv.max); l++) {
    const o = document.createElement("option");
    o.value = String(l);
    o.textContent = `★${l}`;
    if (l === saved) o.selected = true;
    ui.level.appendChild(o);
  }
}

const level = () => Number(ui.level.value || levels[course]?.default || 5);
const chartKey = () => `${course}:${level()}`;

function progress(stage: string | null, f = 0) {
  ui.progress.hidden = stage === null;
  ui.progressBar.style.width = `${Math.round(f * 100)}%`;
  const names: Record<string, string> = {
    analyze: "Analyzing the track", mel: "Spectrogram", encode: "Listening (audio encoder)", grid: "Finding the beat grid",
    decode: "Placing notes", load: "Loading the model",
  };
  ui.progressText.textContent = stage ? `${names[stage] ?? stage} … ${Math.round(f * 100)}%` : "";
}

worker.onmessage = (ev: MessageEvent<WorkerOut>) => {
  const m = ev.data;
  if (m.type === "ready") {
    ready = true;
    levels = m.meta.levels;
    ui.backend.textContent = `model ready · ${m.backend}`;
    markCourse();
    if (audio && !analysis) void analyze();
  } else if (m.type === "progress") {
    progress(m.stage, m.f);
  } else if (m.type === "analyzed") {
    analysis = m;
    bpm = Math.round(m.tempo.bpm * 100) / 100;
    shift = 0;
    ui.shift.textContent = "grid +0 beat";
    ui.bpm.value = String(bpm);
    setTrim(m.trim);
    ui.trackInfo.textContent = `${fmtTime(m.duration)} · detected ${m.tempo.bpm.toFixed(2)} BPM`;
    busy = false;
    progress(null);
    void generate();
  } else if (m.type === "generated") {
    busy = false;
    progress(null);
    charts.set(`${m.course}:${m.level}`, m.tja);
    ui.gen.disabled = false;
    console.info(`[gen] ${m.course} ★${m.level}: ${m.notes} notes in ${(m.ms / 1000).toFixed(1)} s`);
    if (m.course === course && m.level === level()) void show();
  } else if (m.type === "error") {
    busy = false;
    ui.gen.disabled = false;
    progress(null);
    ui.backend.textContent = "error";
    ui.stats.textContent = `Error: ${m.message}`;
    console.error(m.message);
  }
};

// ---------- loading a file
async function loadFile(f: File) {
  player.pause();
  setPlaying(false);
  fileName = f.name.replace(/\.[^.]+$/, "");
  ui.dropMain.textContent = f.name;
  ui.dropSub.textContent = "decoding…";
  const buf = await f.arrayBuffer();
  const ctx = new AudioContext();
  try {
    audio = await ctx.decodeAudioData(buf);
  } catch {
    ui.dropSub.textContent = "could not decode this file";
    return;
  } finally {
    void ctx.close();
  }
  ui.dropSub.textContent = "drop another track to replace it";
  ui.trackName.textContent = fileName;
  ui.trackInfo.textContent = fmtTime(audio.duration);
  ui.trackPanel.hidden = false;
  analysis = null;
  charts.clear();
  shownKey = "";
  if (ready) void analyze();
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
  if (!audio || busy) return;
  busy = true;
  ui.gen.disabled = true;
  progress("analyze", 0);
  const y = await mono22k(audio);
  send({ type: "analyze", y, maxLen: Number(ui.maxlen.value) }, [y.buffer]);
}

// ---------- trim
function snapToBar(t: number): number {
  if (!analysis) return t;
  let best = analysis.bars[0] ?? 0;
  for (const b of analysis.bars) if (Math.abs(b - t) < Math.abs(best - t)) best = b;
  return best;
}

function setTrim(t: Trim) {
  trim = { ...t };
  const d = analysis?.duration ?? 1;
  for (const el of [ui.trimStart, ui.trimEnd]) {
    el.max = String(d);
    el.step = "0.01";
  }
  ui.trimStart.value = String(trim.start);
  ui.trimEnd.value = String(trim.end);
  ui.trimStartV.textContent = fmtTime(trim.start);
  ui.trimEndV.textContent = `${fmtTime(trim.end)} (${fmtTime(trim.end - trim.start)})`;
  drawOverview();
}

function onTrimInput() {
  if (!analysis || !trim) return;
  let s = snapToBar(Number(ui.trimStart.value));
  let e = snapToBar(Number(ui.trimEnd.value));
  const bar = 240 / bpm;
  if (e - s < 4 * bar) e = s + 4 * bar;
  e = Math.min(e, analysis.duration);
  s = Math.max(0, Math.min(s, e - bar));
  // a cut that stops before the end of the track rings out over a bar
  setTrim({ start: s, end: e, fade: analysis.duration - e > 1 ? Math.min(bar, 2.5) : 0 });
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
  if (!analysis) return;
  const ov = analysis.overview;
  let lo = Infinity, hi = -Infinity;
  for (const v of ov) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  const d = analysis.duration;
  const x = (t: number) => (t / d) * r.width;
  if (trim) {
    g.fillStyle = "#f7c5311c";
    g.fillRect(x(trim.start), 0, x(trim.end) - x(trim.start), r.height);
    g.fillStyle = "#f7c5310d";
    g.fillRect(x(trim.end), 0, x(trim.end + trim.fade) - x(trim.end), r.height);
  }
  g.fillStyle = "#5b4f6b";
  const w = r.width / ov.length;
  for (let i = 0; i < ov.length; i++) {
    const t = (i + 0.5) / ov.length * d;
    const inside = trim && t >= trim.start && t <= trim.end;
    const hgt = ((ov[i] - lo) / Math.max(1e-6, hi - lo)) * (r.height - 8);
    g.fillStyle = inside ? "#c9a64a" : "#4a4255";
    g.fillRect(i * w, r.height - 4 - hgt, Math.max(1, w - 0.5), hgt);
  }
  if (trim) {
    g.fillStyle = "#f7c531";
    g.fillRect(x(trim.start) - 1, 0, 2, r.height);
    g.fillRect(x(trim.end) - 1, 0, 2, r.height);
  }
  const t = player.currentTime;
  if (trim && shownKey && t > 0) {
    g.fillStyle = "#fff";
    g.fillRect(x(trim.start + t) - 0.5, 0, 1, r.height);
  }
}

// ---------- generation and playback
function wav(b: AudioBuffer, t: Trim): Blob {
  const chans = Array.from({ length: Math.min(2, b.numberOfChannels) }, (_, c) => cutAudio(b.getChannelData(c), b.sampleRate, t));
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

async function generate() {
  if (!audio || !analysis || !trim || busy) return;
  const key = `${trim.start}:${trim.end}:${trim.fade}:${bpm}:${shift}`;
  if (key !== cutKey) {
    charts.clear();
    cutKey = key;
    shownKey = "";
  }
  if (charts.has(chartKey())) return show();
  busy = true;
  ui.gen.disabled = true;
  progress("mel", 0);
  send({ type: "generate", trim, course, level: level(), bpm, shift, title: fileName, wave: `${fileName}.wav`, seed: 0 });
}

async function show() {
  const tja = charts.get(chartKey());
  if (!tja || !audio || !trim) return;
  const key = `${cutKey}|${chartKey()}`;
  const t = player.currentTime;
  const wasPlaying = player.playing;
  if (!shownKey.startsWith(cutKey + "|") || !wavUrl) {
    if (wavUrl) URL.revokeObjectURL(wavUrl);
    wavBlob = wav(audio, trim);
    wavUrl = URL.createObjectURL(wavBlob);
    await player.loadAudio(wavUrl, (d) => {
      ui.seek.max = String(d || 1);
      ui.dur.textContent = fmtTime(d);
    });
  }
  shownKey = key;
  const song = parseTja(tja);
  const c = song.courses.get(course);
  lane.setBpm(song.bpm);
  lane.setChart(c?.events ?? [], c?.bars ?? [], song.offsetSec);
  player.setOffset(song.offsetSec);
  player.setNoteStreams([], sfxNotes(c?.events ?? [], song.bpm));
  ui.laneTitle.textContent = `${course} ★${level()}`;
  ui.stats.textContent = stats(c?.events ?? []);
  ui.play.disabled = false;
  ui.dlTja.disabled = ui.dlWav.disabled = false;
  player.seek(t);
  if (wasPlaying) await player.play();
  else draw(player.currentTime);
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

ui.courseSeg.addEventListener("click", (ev) => {
  const b = (ev.target as HTMLElement).closest<HTMLButtonElement>("button[data-course]");
  if (!b) return;
  course = b.dataset.course!;
  localStorage.setItem("gen.course", course);
  markCourse();
  void generate();
});
ui.level.addEventListener("change", () => {
  localStorage.setItem(`gen.level.${course}`, ui.level.value);
  void generate();
});
ui.trimStart.addEventListener("input", onTrimInput);
ui.trimEnd.addEventListener("input", onTrimInput);
ui.trimAuto.addEventListener("click", () => analysis && setTrim(analysis.trim));
ui.maxlen.addEventListener("change", () => {
  if (audio && !busy) {
    analysis = null;
    void analyze();
  }
});
ui.overview.addEventListener("click", (e) => {
  if (!analysis || !trim) return;
  const r = ui.overview.getBoundingClientRect();
  const t = ((e.clientX - r.left) / r.width) * analysis.duration;
  // click inside the cut seeks; outside moves the nearer edge
  if (shownKey && t >= trim.start && t <= trim.end) player.seek(t - trim.start);
  else if (Math.abs(t - trim.start) < Math.abs(t - trim.end)) {
    ui.trimStart.value = String(t);
    onTrimInput();
  } else {
    ui.trimEnd.value = String(t);
    onTrimInput();
  }
});
const setBpm = (v: number) => {
  if (!Number.isFinite(v) || v < 40 || v > 400) return;
  bpm = Math.round(v * 100) / 100;
  ui.bpm.value = String(bpm);
};
ui.bpm.addEventListener("change", () => setBpm(Number(ui.bpm.value)));
ui.bpmHalf.addEventListener("click", () => setBpm(bpm / 2));
ui.bpmDouble.addEventListener("click", () => setBpm(bpm * 2));
ui.shift.addEventListener("click", () => {
  shift = (shift + 0.5) % 4;
  ui.shift.textContent = `grid +${shift} beat`;
  void generate();
});
ui.gen.addEventListener("click", () => void generate());

ui.play.addEventListener("click", () => void togglePlay());
ui.seek.addEventListener("input", () => {
  seeking = true;
  player.seek(Number(ui.seek.value));
  seeking = false;
});
const applyVol = () => {
  player.setMusicVolume(Number(ui.volMusic.value));
  sfx.setVolume(Number(ui.volSfx.value));
};
ui.volMusic.addEventListener("input", applyVol);
ui.volSfx.addEventListener("input", applyVol);
applyVol();
ui.dlTja.addEventListener("click", () => {
  const tja = charts.get(chartKey());
  if (tja) download(`${fileName}.tja`, new Blob([tja], { type: "text/plain" }));
});
ui.dlWav.addEventListener("click", () => wavBlob && download(`${fileName}.wav`, wavBlob));

window.addEventListener("keydown", (ev) => {
  if (ev.target instanceof HTMLSelectElement || (ev.target instanceof HTMLInputElement && ev.target.type !== "range")) return;
  if (ev.code === "Space") {
    ev.preventDefault();
    void togglePlay();
  } else if (ev.code === "ArrowLeft" || ev.code === "ArrowRight") {
    ev.preventDefault();
    player.seek(player.currentTime + (ev.code === "ArrowLeft" ? -5 : 5));
  } else if (/^Digit[1-4]$/.test(ev.code)) {
    course = COURSES[Number(ev.code.slice(5)) - 1];
    localStorage.setItem("gen.course", course);
    markCourse();
    void generate();
  }
});
const resize = () => {
  lane.resize();
  drawOverview();
  draw(player.currentTime);
};
window.addEventListener("resize", resize);
setInterval(() => player.playing && drawOverview(), 250);
resize();
markCourse();
send({ type: "init", base: new URL("model/", document.baseURI).href, backend: new URLSearchParams(location.search).get("backend") });

// ?src=<url>: load a track by URL (e.g. /api/audio/... from the local dataset server)
const srcParam = new URLSearchParams(location.search).get("src");
if (srcParam) {
  void fetch(srcParam)
    .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then((b) => loadFile(new File([b], decodeURIComponent(srcParam.split("/").pop() || "track"))))
    .catch((e) => (ui.dropSub.textContent = `could not load ${srcParam}: ${e}`));
}
