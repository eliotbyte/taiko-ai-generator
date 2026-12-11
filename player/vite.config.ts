import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import { taikoAssetsPlugin } from "./vite-plugin-taiko-assets";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export default defineConfig({
  root: ".",
  server: {
    fs: { allow: [root] },
    port: 5173,
  },
  publicDir: "public",
  plugins: [taikoAssetsPlugin(root)],
});
