import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The @vitavision packages (ui, forms, charts, stage2d) are published npm
// packages, so their peer dependencies (react, react-dom) resolve to this
// project's own copies like any other package's. While the design system was a
// `file:` dependency (@vitavision/lab-ui) it carried
// its own node_modules, which meant two React instances in one page -- every
// hook its components called threw "Invalid hook call" -- and both a
// `resolve.alias` and a Vitest `server.deps.inline` entry existed here to force
// a single copy. Both are gone with the cause.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
      "/ws": {
        target: "ws://127.0.0.1:8000",
        ws: true,
      },
    },
  },
  build: {
    outDir: "dist",
  },
  test: {
    // M1 tested only pure functions and needed no DOM. M2 has screens whose logic --
    // which warnings block a commit, how a two-channel sample renders -- is only
    // meaningful once rendered, so the suite gets a document. happy-dom rather than
    // jsdom: same API surface for what is used here, considerably faster to start.
    environment: "happy-dom",
    // `e2e/` is Playwright's (bun run test:screens), not Vitest's.
    include: ["src/**/*.test.{ts,tsx}"],
    globals: false,
    setupFiles: ["./src/test-setup.ts"],
  },
});
