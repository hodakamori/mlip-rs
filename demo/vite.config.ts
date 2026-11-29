import { defineConfig } from "vite";

// Static site: every asset is served relative to the page, so the build can be
// hosted under any path (S3 + CloudFront in production, `vite preview` locally).
export default defineConfig({
  base: "./",
  worker: { format: "es" },
  build: {
    target: "es2022",
    // the wasm module (~33 MB) is a hashed asset, cached immutably
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 2000,
  },
  test: {
    include: ["tests/**/*.test.ts"],
  },
});
