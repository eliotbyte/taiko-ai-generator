import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import { taikoAssetsPlugin } from "./vite-plugin-taiko-assets";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "..");
// cross-origin isolation: multi-threaded WASM for onnxruntime-web
const isolation = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };

export default defineConfig({
  root: ".",
  base: "./",
  server: {
    fs: { allow: [root] },
    port: 5173,
    headers: isolation,
  },
  preview: { headers: isolation },
  publicDir: "public",
  plugins: [taikoAssetsPlugin(root)],
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  worker: { format: "es" },
  build: {
    target: "es2022",
    // only the generator is published; compare.html (original vs model) is for `npm run dev`
    rollupOptions: { input: { index: path.resolve(here, "index.html") } },
  },
});
