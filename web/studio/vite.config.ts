import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// STUDIO_BASE is the URL path the app is served from, e.g. /lidmas_cpp/studio/ on GitHub Pages.
export default defineConfig({
  base: process.env.STUDIO_BASE ?? "/",
  plugins: [react()],
  worker: { format: "es" },
  test: { include: ["tests/**/*.test.ts"] },
});
