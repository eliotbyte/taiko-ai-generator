import fs from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";

const MIME: Record<string, string> = {
  ".json": "application/json",
  ".tja": "text/plain; charset=utf-8",
  ".png": "image/png",
  ".ogg": "audio/ogg",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
};

function sendFile(res: import("http").ServerResponse, filePath: string) {
  const ext = path.extname(filePath).toLowerCase();
  const type = MIME[ext] ?? "application/octet-stream";
  res.statusCode = 200;
  res.setHeader("Content-Type", type);
  res.setHeader("Access-Control-Allow-Origin", "*");
  // no cache — otherwise browser keeps old square PNGs / manifest
  res.setHeader("Cache-Control", "no-store");
  fs.createReadStream(filePath).pipe(res);
}

function isStripManifest(dir: string): boolean {
  const man = path.join(dir, "manifest.json");
  if (!fs.existsSync(man)) return false;
  try {
    const entries = JSON.parse(fs.readFileSync(man, "utf8")) as Array<{
      sd_meta?: string;
      sd_mel_png?: string;
    }>;
    const e = entries[0];
    if (!e?.sd_meta) return false;
    const metaName = String(e.sd_meta).replace(/^golden\//, "");
    const metaPath = path.join(dir, metaName);
    if (!fs.existsSync(metaPath)) return false;
    const meta = JSON.parse(fs.readFileSync(metaPath, "utf8")) as {
      layout?: string;
    };
    return meta.layout === "strip_split";
  } catch {
    return false;
  }
}

function manifestEntryCount(dir: string): number {
  try {
    const man = path.join(dir, "manifest.json");
    const entries = JSON.parse(fs.readFileSync(man, "utf8")) as unknown[];
    return Array.isArray(entries) ? entries.length : 0;
  } catch {
    return 0;
  }
}

/** TAIKO_GOLDEN_DIR if it has a manifest, else slotnet's generated charts, else legacy dirs. */
function resolveGoldenDir(repoRoot: string): string {
  if (process.env.TAIKO_GOLDEN_DIR) {
    const envDir = path.resolve(repoRoot, process.env.TAIKO_GOLDEN_DIR);
    if (fs.existsSync(path.join(envDir, "manifest.json"))) return envDir;
  }
  const slotnet = path.join(repoRoot, "workspace/train/outputs/slotnet/golden");
  if (fs.existsSync(path.join(slotnet, "manifest.json"))) return slotnet;

  const candidates = [
    path.join(repoRoot, "workspace/train/outputs/v09/golden_strip"),
    path.join(repoRoot, "workspace/train/outputs/v09/golden_strips"),
  ];

  if (process.env.TAIKO_GOLDEN_DIR) {
    const envDir = path.resolve(repoRoot, process.env.TAIKO_GOLDEN_DIR);
    if (isStripManifest(envDir)) return envDir;
    console.warn(
      `[taiko-assets] ignoring TAIKO_GOLDEN_DIR=${process.env.TAIKO_GOLDEN_DIR} (not strip_split)`,
    );
  }

  const strips = candidates.filter(isStripManifest);
  if (strips.length) {
    strips.sort((a, b) => manifestEntryCount(b) - manifestEntryCount(a));
    return strips[0];
  }

  const fallbacks = [
    path.join(repoRoot, "workspace/train/outputs/v09/golden"),
    path.join(repoRoot, "workspace/train/outputs/v08/golden"),
    path.join(repoRoot, "workspace/train/outputs/v07/golden"),
    path.join(repoRoot, "workspace/train/outputs/v05/golden"),
    path.join(repoRoot, "workspace/train/outputs/m4/golden"),
  ];
  for (const d of fallbacks) {
    if (fs.existsSync(path.join(d, "manifest.json"))) return d;
  }
  return candidates[0];
}

export function taikoAssetsPlugin(repoRoot: string): Plugin {
  const audioRoot = path.join(repoRoot, "dataset/ESE");

  return {
    name: "taiko-assets",
    configureServer(server) {
      // resolve once per server boot; log loudly so it's obvious in the terminal
      const goldenDir = resolveGoldenDir(repoRoot);
      console.log(`[taiko-assets] golden dir: ${goldenDir}`);
      console.log(
        `[taiko-assets] strip_split=${isStripManifest(goldenDir)}`,
      );
      const manifestPath = path.join(goldenDir, "manifest.json");

      server.middlewares.use((req, res, next) => {
        const url = req.url?.split("?")[0] ?? "";
        try {
          if (url === "/api/golden-info") {
            res.statusCode = 200;
            res.setHeader("Content-Type", "application/json");
            res.setHeader("Cache-Control", "no-store");
            res.end(
              JSON.stringify({
                goldenDir,
                strip: isStripManifest(goldenDir),
                env: process.env.TAIKO_GOLDEN_DIR ?? null,
              }),
            );
            return;
          }
          if (url === "/api/manifest.json") {
            if (!fs.existsSync(manifestPath)) {
              res.statusCode = 404;
              res.end("manifest not found — run generate_golden_charts.py");
              return;
            }
            return sendFile(res, manifestPath);
          }
          if (url.startsWith("/api/golden/")) {
            const rel = decodeURIComponent(url.slice("/api/golden/".length));
            const file = path.normalize(path.join(goldenDir, rel));
            if (!file.startsWith(goldenDir) || !fs.existsSync(file)) {
              res.statusCode = 404;
              res.end("not found");
              return;
            }
            return sendFile(res, file);
          }
          if (url.startsWith("/api/audio/")) {
            const rel = decodeURIComponent(url.slice("/api/audio/".length));
            const file = path.normalize(path.join(audioRoot, rel));
            if (!file.startsWith(audioRoot) || !fs.existsSync(file)) {
              res.statusCode = 404;
              res.end("not found");
              return;
            }
            return sendFile(res, file);
          }
        } catch {
          res.statusCode = 500;
          res.end("error");
          return;
        }
        next();
      });
    },
  };
}
