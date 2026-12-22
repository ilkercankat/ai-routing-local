import path from "node:path"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"
import { defineConfig } from "vite"

export default defineConfig({
  base: "/",
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": path.resolve(import.meta.dirname, "./src") },
  },
  server: {
    proxy: {
      "/pano": process.env.PANO_TARGET ?? "http://127.0.0.1:8765",
    },
  },
  build: {
    outDir: "../src/ai_routing/web_dist",
    emptyOutDir: true,
    sourcemap: false,
    assetsInlineLimit: 0,
  },
})
