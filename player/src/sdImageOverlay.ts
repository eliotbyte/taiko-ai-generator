/** SD-preview overlay: mel | chart | pred, shared playhead. */

export interface SdMeta {
  /** Legacy square edge; for strips prefer width. */
  size: number;
  width?: number;
  height?: number;
  cell_w: number;
  cell_h: number;
  slots_per_row: number;
  n_rows: number;
  row_h: number;
  mel_h: number;
  chart_h: number;
  n_slots: number;
  offset_sec: number;
  chart_times: number[];
  layout?: "stacked" | "split_pair" | "strip_split";
  song_id?: string;
  course?: string;
}

export function slotIndexAtChartTime(chartTimes: number[], chartSec: number): number {
  if (!chartTimes.length) return 0;
  let lo = 0;
  let hi = chartTimes.length - 1;
  if (chartSec <= chartTimes[0]) return 0;
  if (chartSec >= chartTimes[hi]) return hi;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (chartTimes[mid] <= chartSec) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export function slotToPixel(
  slot: number,
  meta: SdMeta,
  panelH: number,
): { x: number; y0: number; y1: number } {
  if (meta.layout === "strip_split" || meta.n_rows === 1) {
    const x = slot * meta.cell_w + meta.cell_w * 0.5;
    return { x, y0: 0, y1: panelH };
  }
  const row = Math.floor(slot / meta.slots_per_row);
  const col = slot % meta.slots_per_row;
  const x = col * meta.cell_w + meta.cell_w * 0.5;
  const y0 = row * meta.row_h;
  const y1 = y0 + meta.row_h;
  return { x, y0, y1 };
}

async function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error(`png load failed ${url}`));
    // bust HTTP cache so old 1024² squares can't stick
    im.src = url.includes("?") ? `${url}&_=${Date.now()}` : `${url}?_=${Date.now()}`;
  });
}

type Panel = "mel" | "chart" | "pred";

export class SdImageOverlay {
  private melImg: HTMLImageElement | null = null;
  private chartImg: HTMLImageElement | null = null;
  private predImg: HTMLImageElement | null = null;
  private meta: SdMeta | null = null;
  private preview: Record<Panel, HTMLCanvasElement>;
  private lightboxEl: HTMLElement;
  private lightbox: Record<Panel, HTMLCanvasElement>;
  private open = false;
  private _lastChartSec = 0;

  constructor(
    previewMel: HTMLCanvasElement,
    previewChart: HTMLCanvasElement,
    previewPred: HTMLCanvasElement,
    lightbox: HTMLElement,
    lightboxMel: HTMLCanvasElement,
    lightboxChart: HTMLCanvasElement,
    lightboxPred: HTMLCanvasElement,
  ) {
    this.preview = {
      mel: previewMel,
      chart: previewChart,
      pred: previewPred,
    };
    this.lightboxEl = lightbox;
    this.lightbox = {
      mel: lightboxMel,
      chart: lightboxChart,
      pred: lightboxPred,
    };

    const openLb = () => this.showLightbox();
    for (const c of Object.values(this.preview)) {
      c.addEventListener("click", openLb);
    }
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox || (e.target as HTMLElement).id === "sd-lightbox-close") {
        this.hideLightbox();
      }
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") this.hideLightbox();
    });
  }

  async load(opts: {
    metaUrl: string;
    melPngUrl?: string;
    chartPngUrl?: string;
    predPngUrl?: string;
    stackedPngUrl?: string;
  }): Promise<void> {
    const meta = await fetch(
      opts.metaUrl.includes("?")
        ? `${opts.metaUrl}&_=${Date.now()}`
        : `${opts.metaUrl}?_=${Date.now()}`,
      { cache: "no-store" },
    ).then((r) => {
      if (!r.ok) throw new Error(`meta ${r.status}`);
      return r.json() as Promise<SdMeta>;
    });

    if (meta.layout !== "strip_split") {
      this.clear();
      throw new Error(
        `refuse non-strip layout=${meta.layout ?? "?"} — need golden_strips`,
      );
    }

    let mel: HTMLImageElement | null = null;
    let chart: HTMLImageElement | null = null;
    let pred: HTMLImageElement | null = null;

    if (opts.melPngUrl && opts.chartPngUrl) {
      const imgs = await Promise.all([
        loadImage(opts.melPngUrl),
        loadImage(opts.chartPngUrl),
      ]);
      mel = imgs[0];
      chart = imgs[1];
      // square PNGs = old split_pair session — do not draw
      if (mel.naturalWidth <= mel.naturalHeight * 2) {
        this.clear();
        throw new Error(
          `refuse square/near-square mel ${mel.naturalWidth}x${mel.naturalHeight}`,
        );
      }
      if (opts.predPngUrl) {
        try {
          pred = await loadImage(opts.predPngUrl);
          if (pred.naturalWidth <= pred.naturalHeight * 2) pred = null;
        } catch {
          pred = null;
        }
      }
    } else {
      this.clear();
      throw new Error("need mel+chart strip pngs");
    }

    this.meta = meta;
    this.melImg = mel;
    this.chartImg = chart;
    this.predImg = pred;
    this.draw(0);
  }

  /** Debug: bitmap sizes currently drawn. */
  imageSizes(): { mel?: string; chart?: string; pred?: string } {
    const fmt = (im: HTMLImageElement | null) =>
      im ? `${im.naturalWidth}x${im.naturalHeight}` : undefined;
    return {
      mel: fmt(this.melImg),
      chart: fmt(this.chartImg),
      pred: fmt(this.predImg),
    };
  }

  async setPred(url: string | null): Promise<void> {
    if (!url) {
      this.predImg = null;
      this.draw(this._lastChartSec);
      return;
    }
    try {
      this.predImg = await loadImage(url);
    } catch {
      this.predImg = null;
    }
    this.draw(this._lastChartSec);
  }

  clear(): void {
    this.melImg = null;
    this.chartImg = null;
    this.predImg = null;
    this.meta = null;
    for (const c of Object.values(this.preview)) {
      const ctx = c.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#111";
        ctx.fillRect(0, 0, c.width, c.height);
      }
    }
  }

  showLightbox(): void {
    if (!this.chartImg || !this.meta) return;
    this.open = true;
    this.lightboxEl.classList.add("open");
    this.lightboxEl.setAttribute("aria-hidden", "false");
    this.drawLightbox(this._lastChartSec);
  }

  hideLightbox(): void {
    this.open = false;
    this.lightboxEl.classList.remove("open");
    this.lightboxEl.setAttribute("aria-hidden", "true");
  }

  draw(chartSec: number): void {
    this._lastChartSec = chartSec;
    this.drawOn(this.preview.mel, this.melImg, chartSec, true, "mel");
    this.drawOn(this.preview.chart, this.chartImg, chartSec, true, "chart");
    this.drawOn(this.preview.pred, this.predImg, chartSec, true, "pred");
    if (this.open) this.drawLightbox(chartSec);
  }

  private drawLightbox(chartSec: number): void {
    this.drawOn(this.lightbox.mel, this.melImg, chartSec, false, "mel");
    this.drawOn(this.lightbox.chart, this.chartImg, chartSec, false, "chart");
    this.drawOn(this.lightbox.pred, this.predImg, chartSec, false, "pred");
  }

  private panelSize(
    img: HTMLImageElement,
    kind: Panel,
  ): { w: number; h: number } {
    // Always trust the PNG bitmap. Strip metas set size=width which used to
    // make a giant square canvas (size×size) and squash the strip into it.
    const nw = img.naturalWidth;
    const nh = img.naturalHeight;
    if (nw > 0 && nh > 0) return { w: nw, h: nh };

    const meta = this.meta!;
    if (meta.layout === "strip_split" || meta.n_rows === 1) {
      const w = meta.width ?? 1024;
      if (kind === "mel") return { w, h: meta.mel_h || 128 };
      return { w, h: meta.chart_h || 128 };
    }
    const s = meta.size || 1024;
    return { w: s, h: s };
  }

  private drawOn(
    canvas: HTMLCanvasElement,
    img: HTMLImageElement | null,
    chartSec: number,
    fitPreview: boolean,
    kind: Panel,
  ): void {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    if (!img || !this.meta) {
      ctx.fillStyle = "#111";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#666";
      ctx.font = "14px sans-serif";
      ctx.fillText(`No ${kind}`, 12, 24);
      return;
    }
    const { w, h } = this.panelSize(img, kind);

    if (fitPreview || canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    ctx.drawImage(img, 0, 0, w, h);

    const slot = slotIndexAtChartTime(this.meta.chart_times, chartSec);
    const { x, y0, y1 } = slotToPixel(slot, this.meta, h);
    const stroke =
      kind === "pred" ? "rgba(224,144,255,0.95)" : "rgba(255,255,0,0.95)";
    const fill =
      kind === "pred" ? "rgba(224,144,255,0.12)" : "rgba(255,255,0,0.12)";
    ctx.strokeStyle = stroke;
    ctx.lineWidth = Math.max(2, Math.round(w / 512));
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y1);
    ctx.stroke();

    ctx.fillStyle = fill;
    const bandW = Math.max(this.meta.cell_w, 4);
    ctx.fillRect(x - bandW / 2, 0, bandW, h);
  }
}
