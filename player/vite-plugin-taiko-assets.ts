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

/** Serves a file, honouring a single-range Range header (audio seeking needs 206 responses). */
function sendFile(res: import("http").ServerResponse, filePath: string, range?: string) {
  const ext = path.extname(filePath).toLowerCase();
  const type = MIME[ext] ?? "application/octet-stream";
  const size = fs.statSync(filePath).size;
  res.setHeader("Content-Type", type);
  res.setHeader("Accept-Ranges", "bytes");
  res.setHeader("Access-Control-Allow-Origin", "*");
  // no cache: charts are regenerated in place
  res.setHeader("Cache-Control", "no-store");
  const m = range?.match(/^bytes=(\d*)-(\d*)$/);
  if (m && (m[1] || m[2])) {
    let start = m[1] ? Number(m[1]) : size - Number(m[2]);
    let end = m[1] && m[2] ? Number(m[2]) : size - 1;
    start = Math.max(0, start);
    end = Math.min(size - 1, end);
    if (start > end) {
      res.statusCode = 416;
      res.setHeader("Content-Range", `bytes */${size}`);
      res.end();
      return;
    }
    res.statusCode = 206;
    res.setHeader("Content-Range", `bytes ${start}-${end}/${size}`);
    res.setHeader("Content-Length", String(end - start + 1));
    fs.createReadStream(filePath, { start, end }).pipe(res);
    return;
  }
  res.statusCode = 200;
  res.setHeader("Content-Length", String(size));
  fs.createReadStream(filePath).pipe(res);
}

/** TAIKO_GOLDEN_DIR if it has a manifest, else slotnet's generated charts. */
function resolveGoldenDir(repoRoot: string): string {
  if (process.env.TAIKO_GOLDEN_DIR) {
    const envDir = path.resolve(repoRoot, process.env.TAIKO_GOLDEN_DIR);
    if (fs.existsSync(path.join(envDir, "manifest.json"))) return envDir;
  }
  return path.join(repoRoot, "workspace/train/outputs/slotnet/golden");
}

export function taikoAssetsPlugin(repoRoot: string): Plugin {
  const audioRoot = path.join(repoRoot, "dataset/ESE");

  return {
    name: "taiko-assets",
    configureServer(server) {
      // resolve once per server boot; log loudly so it's obvious in the terminal
      const goldenDir = resolveGoldenDir(repoRoot);
      console.log(`[taiko-assets] golden dir: ${goldenDir}`);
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
                env: process.env.TAIKO_GOLDEN_DIR ?? null,
              }),
            );
            return;
          }
          if (url === "/api/manifest.json") {
            if (!fs.existsSync(manifestPath)) {
              res.statusCode = 404;
              res.end("manifest not found — run workspace/slotnet/generate.py");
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
            return sendFile(res, file, req.headers.range);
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
