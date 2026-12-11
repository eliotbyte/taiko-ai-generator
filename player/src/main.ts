import { DemoPlayer, SfxEngine, fmtTime, type SfxSource } from "./demoPlayer";
import { LaneRenderer } from "./laneRenderer";
import { SdImageOverlay } from "./sdImageOverlay";
import { notesForCourse, parseTja } from "./tjaParser";
import { chartToMedia, mediaToChart } from "./timing";
import type { ManifestEntry, TimedNote } from "./types";

const MANIFEST_URL = "/api/manifest.json";
const GOLDEN_BASE = "/api/golden/";
const AUDIO_BASE = "/api/audio/";

async function fetchText(url: string): Promise<string> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status} ${url}`);
  return r.text();
}

async function loadManifest(): Promise<ManifestEntry[]> {
  return fetch(MANIFEST_URL).then((r) => r.json());
}

function audioUrl(entry: ManifestEntry): string {
  const rel = entry.audio.replace(/^dataset\/ESE\//, "");
  return AUDIO_BASE + encodeURI(rel);
}

function tjaUrl(path: string): string {
  const rel = path.replace(/^golden\//, "");
  return GOLDEN_BASE + encodeURI(rel);
}

function goldenAssetUrl(path: string): string {
  const rel = path.replace(/^golden\//, "");
  return GOLDEN_BASE + encodeURI(rel);
}

export async function boot() {
  const trackSelect = document.getElementById("track-select") as HTMLSelectElement;
  const courseSelect = document.getElementById("course-select") as HTMLSelectElement;
  const btnPlay = document.getElementById("btn-play") as HTMLButtonElement;
  const btnStop = document.getElementById("btn-stop") as HTMLButtonElement;
  const sfxSource = document.getElementById("sfx-source") as HTMLSelectElement;
  const chkDemo = document.getElementById("chk-demo") as HTMLInputElement;
  const timeEl = document.getElementById("time-display")!;
  const statusEl = document.getElementById("status-display")!;

  const canvasGt = document.getElementById("canvas-gt") as HTMLCanvasElement;
  const canvasPred = document.getElementById("canvas-pred") as HTMLCanvasElement;
  const canvasSdMel = document.getElementById("canvas-sd-mel") as HTMLCanvasElement;
  const canvasSdChart = document.getElementById("canvas-sd-chart") as HTMLCanvasElement;
  const canvasSdPred = document.getElementById("canvas-sd-pred") as HTMLCanvasElement;
  const lightbox = document.getElementById("sd-lightbox")!;
  const canvasSdFullMel = document.getElementById(
    "canvas-sd-full-mel",
  ) as HTMLCanvasElement;
  const canvasSdFullChart = document.getElementById(
    "canvas-sd-full-chart",
  ) as HTMLCanvasElement;
  const canvasSdFullPred = document.getElementById(
    "canvas-sd-full-pred",
  ) as HTMLCanvasElement;
  const sdCaptionEl = document.getElementById("sd-caption") as HTMLTextAreaElement;
  const sdPredCkptEl = document.getElementById("sd-pred-ckpt") as HTMLSelectElement;
  const sdColPred = document.getElementById("sd-col-pred")!;
  const laneGt = new LaneRenderer(canvasGt);
  const lanePred = new LaneRenderer(canvasPred);
  const sdOverlay = new SdImageOverlay(
    canvasSdMel,
    canvasSdChart,
    canvasSdPred,
    lightbox,
    canvasSdFullMel,
    canvasSdFullChart,
    canvasSdFullPred,
  );

  const PRED_LABELS: Record<string, string> = {
    v10_t1: "t1 v01 Normal",
    v10_t2: "t2 v01 4diff",
    v10_t3: "t3 v04 rolls",
    v10_t4: "t4 finetune",
    v10_t5: "t5 deep 6L",
    v10_t6: "t6 KA-boost",
    v10_t7: "t7 DON/KA bal",
    v10_t8: "t8 KA3/DON2",
    v10_t9: "t9 time-bias",
    v10_t10: "t10 xattn4",
    v10_t11: "t11 hitCE",
    v10_t12: "t12 hitCE2",
    v10_t13: "t13 DON",
    v10_t14: "t14 type",
    v10_t15: "t15 stabilize",
    v10_t15d: "t15 roll-merge ★",
    v10_t16: "t16 stabilize2",
    v10_t17: "t17 rest1.5",
    v10_t18: "t18 bigram",
  };

  function sortCkptKeys(keys: string[]): string[] {
    const order = [
      "v10_t1",
      "v10_t2",
      "v10_t3",
      "v10_t4",
      "v10_t5",
      "v10_t6",
      "v10_t7",
      "v10_t8",
      "v10_t9",
      "v10_t10",
      "v10_t11",
      "v10_t12",
      "v10_t13",
      "v10_t14",
      "v10_t15",
      "v10_t15d",
      "v10_t16",
      "v10_t17",
      "v10_t18",
      "v10_t19",
    ];
    return [...keys].sort((a, b) => {
      const ai = order.indexOf(a);
      const bi = order.indexOf(b);
      if (ai >= 0 || bi >= 0) {
        if (ai < 0) return 1;
        if (bi < 0) return -1;
        return ai - bi;
      }
      const an = /^\d+$/.test(a);
      const bn = /^\d+$/.test(b);
      if (an && bn) return Number(a) - Number(b);
      if (an && !bn) return 1;
      if (!an && bn) return -1;
      return a.localeCompare(b);
    });
  }

  function fillPredCkptSelect(entry: ManifestEntry): string | null {
    sdPredCkptEl.innerHTML = "";
    const preds = entry.sd_preds ?? {};
    // Prefer model preds (v10_*); hide legacy SD-XL LoRA steps unless nothing else.
    const modelKeys = Object.keys(preds).filter((k) => k.startsWith("v10_"));
    const keys = sortCkptKeys(modelKeys.length ? modelKeys : Object.keys(preds));
    if (!keys.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "(no preds yet)";
      sdPredCkptEl.appendChild(opt);
      sdPredCkptEl.disabled = true;
      return null;
    }
    sdPredCkptEl.disabled = false;
    for (const k of keys) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = PRED_LABELS[k] ?? k;
      sdPredCkptEl.appendChild(opt);
    }
    const def =
      entry.sd_pred_default && keys.includes(entry.sd_pred_default)
        ? entry.sd_pred_default
            : keys.includes("v10_t11")
              ? "v10_t11"
              : keys.includes("v10_t6")
                ? "v10_t6"
                : keys.includes("v10_t3")
                  ? "v10_t3"
                  : keys.includes("v10_t2")
                    ? "v10_t2"
                    : keys.includes("v10_t1")
                      ? "v10_t1"
                      : keys.includes("v10_e3b3")
                        ? "v10_e3b3"
                        : keys[keys.length - 1];
    sdPredCkptEl.value = def;
    return preds[def] ?? null;
  }

  const sfx = new SfxEngine();
  let gtNotes: TimedNote[] = [];
  let predNotes: TimedNote[] = [];
  let current: ManifestEntry | null = null;
  let demoStartSec: number | null = null;

  const player = new DemoPlayer(
    (mediaT) => {
      const offset = player.getOffset();
      timeEl.textContent = fmtTime(mediaT);
      laneGt.draw(mediaT, offset, "GT", "#4a90d9");
      lanePred.draw(mediaT, offset, "Pred", "#d94a4a");
      sdOverlay.draw(mediaToChart(mediaT, offset));
    },
    () => {
      statusEl.textContent = "Finished";
    },
    sfx,
  );

  const resize = () => {
    laneGt.resize();
    lanePred.resize();
  };
  window.addEventListener("resize", resize);
  resize();

  const manifest = await loadManifest();
  for (const e of manifest) {
    const opt = document.createElement("option");
    opt.value = e.id;
    opt.textContent = e.title;
    trackSelect.appendChild(opt);
  }

  function applySdPreds(entry: ManifestEntry) {
    const predRel = fillPredCkptSelect(entry);
    const showPred = Boolean(predRel);
    sdColPred.classList.toggle("hidden", !showPred);
    void sdOverlay.setPred(predRel ? goldenAssetUrl(predRel) : null);
  }

  async function refreshPredsFromManifest() {
    if (!current) return;
    try {
      const fresh = await loadManifest();
      const updated = fresh.find((e) => e.id === current!.id);
      if (!updated) return;
      const oldKeys = Object.keys(current.sd_preds ?? {}).sort().join(",");
      const newKeys = Object.keys(updated.sd_preds ?? {}).sort().join(",");
      const oldDefault = current.sd_pred_default ?? "";
      // merge into live entry + track list
      Object.assign(current, updated);
      const idx = manifest.findIndex((e) => e.id === updated.id);
      if (idx >= 0) manifest[idx] = updated;
      // always reload pred PNG — same key can point at overwritten bytes
      if (oldKeys !== newKeys || oldDefault !== (updated.sd_pred_default ?? "")) {
        applySdPreds(current);
      } else if (sdPredCkptEl.value && current.sd_preds?.[sdPredCkptEl.value]) {
        void sdOverlay.setPred(
          goldenAssetUrl(current.sd_preds[sdPredCkptEl.value]),
        );
      }
    } catch {
      /* ignore transient */
    }
  }

  async function loadTrack(entry: ManifestEntry) {
    statusEl.textContent = "Loading…";
    current = entry;
    const course = courseSelect.value;

    const [gtText, predText] = await Promise.all([
      fetchText(tjaUrl(entry.gt_tja)),
      fetchText(tjaUrl(entry.pred_tja)),
    ]);
    const gtSong = parseTja(gtText);
    const predSong = parseTja(predText);
    gtNotes = notesForCourse(gtSong, course);
    predNotes = notesForCourse(predSong, course);
    const gtAll = gtSong.courses.get(course)?.events ?? [];
    const predAll = predSong.courses.get(course)?.events ?? [];
    laneGt.setNotes(gtNotes, gtSong.offsetSec, gtAll);
    lanePred.setNotes(predNotes, predSong.offsetSec, predAll);

    player.setOffset(gtSong.offsetSec);
    demoStartSec = gtSong.demoStartSec;
    const startMedia =
      chkDemo.checked && demoStartSec != null
        ? chartToMedia(demoStartSec, gtSong.offsetSec)
        : 0;
    player.setStartMedia(startMedia);
    player.setNoteStreams(gtNotes, predNotes);
    await player.loadAudio(audioUrl(entry));

    if (entry.sd_meta && (entry.sd_mel_png || entry.sd_chart_png || entry.sd_gt_png)) {
      try {
        const predRel = fillPredCkptSelect(entry);
        const showPred = Boolean(predRel);
        sdColPred.classList.toggle("hidden", !showPred);
        // mel + chart always when present; pred only if file ready
        await sdOverlay.load({
          metaUrl: goldenAssetUrl(entry.sd_meta),
          melPngUrl: entry.sd_mel_png
            ? goldenAssetUrl(entry.sd_mel_png)
            : undefined,
          chartPngUrl: entry.sd_chart_png
            ? goldenAssetUrl(entry.sd_chart_png)
            : entry.sd_gt_png
              ? goldenAssetUrl(entry.sd_gt_png)
              : undefined,
          predPngUrl: predRel ? goldenAssetUrl(predRel) : undefined,
        });
        if (!predRel) await sdOverlay.setPred(null);
        sdOverlay.draw(mediaToChart(startMedia, gtSong.offsetSec));
        const sz = sdOverlay.imageSizes();
        sdCaptionEl.value =
          (entry.sd_caption ?? "") +
          `\n[strip ${sz.mel ?? "?"} mel / ${sz.chart ?? "?"} chart]`;
      } catch (err) {
        console.warn("SD preview load failed", err);
        sdOverlay.clear();
        sdCaptionEl.value = `SD strips not loaded: ${err instanceof Error ? err.message : String(err)}`;
        fillPredCkptSelect(entry);
        sdColPred.classList.add("hidden");
      }
    } else {
      sdOverlay.clear();
      sdCaptionEl.value = "";
      fillPredCkptSelect(entry);
      sdColPred.classList.add("hidden");
    }

    const demoHint =
      demoStartSec != null ? ` demo@${demoStartSec.toFixed(1)}s` : "";
    const ckptHint = Object.keys(entry.sd_preds ?? {}).length
      ? ` | preds ${Object.keys(entry.sd_preds!).join(",")}`
      : " | preds pending";
    statusEl.textContent = `${entry.title} — ${course} | offset ${gtSong.offsetSec.toFixed(3)}${demoHint} | GT ${gtNotes.length} / Pred ${predNotes.length}${ckptHint}`;
    laneGt.draw(startMedia, gtSong.offsetSec, "GT", "#4a90d9");
    lanePred.draw(startMedia, gtSong.offsetSec, "Pred", "#d94a4a");
  }

  trackSelect.addEventListener("change", () => {
    const entry = manifest.find((e) => e.id === trackSelect.value);
    if (entry) void loadTrack(entry);
  });

  courseSelect.addEventListener("change", () => {
    if (current) void loadTrack(current);
  });

  sdPredCkptEl.addEventListener("change", () => {
    if (!current?.sd_preds) return;
    const rel = current.sd_preds[sdPredCkptEl.value];
    void sdOverlay.setPred(rel ? goldenAssetUrl(rel) : null);
  });

  btnPlay.addEventListener("click", () => {
    player.setSfxSource(sfxSource.value as SfxSource);
    const startMedia =
      chkDemo.checked && demoStartSec != null
        ? chartToMedia(demoStartSec, player.getOffset())
        : 0;
    player.setStartMedia(startMedia);
    void player.play();
    statusEl.textContent = "Playing demo…";
  });

  btnStop.addEventListener("click", () => {
    player.stop();
    statusEl.textContent = "Stopped";
    const sm = player.getStartMedia();
    laneGt.draw(sm, player.getOffset(), "GT", "#4a90d9");
    lanePred.draw(sm, player.getOffset(), "Pred", "#d94a4a");
    sdOverlay.draw(mediaToChart(sm, player.getOffset()));
  });

  sfxSource.addEventListener("change", () => {
    player.setSfxSource(sfxSource.value as SfxSource);
  });

  player.setSfxSource(sfxSource.value as SfxSource);

  // pick up preds as infer finishes writing them
  window.setInterval(() => {
    void refreshPredsFromManifest();
  }, 8000);

  if (manifest[0]) {
    trackSelect.value = manifest[0].id;
    await loadTrack(manifest[0]);
  }
}

boot().catch((err: unknown) => {
  console.error(err);
  const statusEl = document.getElementById("status-display");
  const msg = err instanceof Error ? err.message : String(err);
  if (statusEl) statusEl.textContent = `Error: ${msg}`;
});
