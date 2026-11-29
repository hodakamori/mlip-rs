// Browser end-to-end check of the built demo (demo/dist), in headless Chromium.
//
//   npm run build && npm run e2e            (SCREENSHOT_DIR=... to keep screenshots)
//   E2E_BASE=/mlip-rs/ npm run e2e          (served under a path, as on GitHub Pages)
//
// 1. the page loads the wasm module (served gzip-encoded, as deployed) and
//    the default preset (water);
// 2. its single-point energy matches the native kernels (tests/expected.json);
// 3. MD runs (steps advance, temperature is reported, no errors);
// 4. switching to ethanol and relaxing converges;
// 5. the console shows no errors.
import { readFileSync, existsSync, mkdirSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { chromium } from "playwright";

const here = fileURLToPath(new URL(".", import.meta.url));
const dist = join(here, "..", "dist");
const expected = JSON.parse(readFileSync(join(here, "..", "tests", "expected.json"), "utf8"));
if (!existsSync(join(dist, "index.html"))) throw new Error("build the demo first (npm run build)");

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm" };
// the site's path on the server: "/" (S3 + CloudFront) or "/mlip-rs/" (GitHub Pages)
const base = `/${(process.env.E2E_BASE ?? "/").replace(/^\/+|\/+$/g, "")}/`.replace("//", "/");
const server = createServer((req, res) => {
  const pathname = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (!pathname.startsWith(base)) {
    res.writeHead(404).end();
    return;
  }
  const path = normalize("/" + pathname.slice(base.length)).replace(/^(\.\.[/\\])+/, "");
  const file = join(dist, path === "/" ? "index.html" : path);
  if (!file.startsWith(dist) || !existsSync(file)) {
    res.writeHead(404).end();
    return;
  }
  const type = TYPES[extname(file)] ?? "application/octet-stream";
  if (extname(file) === ".wasm") {
    // as deployed: CloudFront serves the module gzip-encoded (deploy-demo.yml)
    gz[file] ??= gzipSync(readFileSync(file), { level: 9 });
    res.writeHead(200, { "content-type": type, "content-encoding": "gzip", "content-length": gz[file].length });
    res.end(gz[file]);
    return;
  }
  res.writeHead(200, { "content-type": type });
  res.end(readFileSync(file));
});
const gz = {};
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const url = `http://127.0.0.1:${server.address().port}${base}`;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
const consoleErrors = [];
page.on("console", (m) => m.type() === "error" && consoleErrors.push(m.text()));
page.on("pageerror", (e) => consoleErrors.push(String(e)));
const shots = process.env.SCREENSHOT_DIR;
if (shots) mkdirSync(shots, { recursive: true });
const check = (ok, msg) => {
  if (!ok) throw new Error(msg);
  console.log(`ok - ${msg}`);
};
const demo = () => page.evaluate(() => window.__demo);

try {
  await page.goto(url);
  await page.waitForFunction(() => window.__demo?.ready && window.__demo.frames > 0, null, { timeout: 120_000 });
  let d = await demo();
  check(d.error === null, `loaded without errors (${d.error})`);

  // single point of the default preset, f32 kernels by default
  const ref = expected.cases.water;
  const n = ref.forces.length / 3;
  const e = Number(await page.locator("#epot").getAttribute("data-value"));
  check(Math.abs(e - ref.energy) < 5e-6 * n, `water energy ${e.toFixed(6)} eV matches native ${ref.energy.toFixed(6)} eV (f32)`);

  // f64: the native result to round-off
  await page.locator('input[name="precision"][value="f64"]').check();
  await page.waitForFunction((r) => Math.abs(Number(document.querySelector("#epot").dataset.value) - r) < 1e-9 * Math.abs(r), ref.energy, { timeout: 30_000 });
  check(true, "f64 energy matches native to 1e-9 relative");
  await page.locator('input[name="precision"][value="f32"]').check();

  // MD
  await page.locator("#md").click();
  await page.waitForFunction(() => window.__demo.last?.mode === "md" && window.__demo.last.step >= 8, null, { timeout: 60_000 });
  d = await demo();
  check(d.error === null && d.last.temperature > 0, `MD runs: step ${d.last.step}, T = ${d.last.temperature.toFixed(0)} K, ${d.last.msCompute.toFixed(0)} ms per evaluation`);
  if (shots) await page.screenshot({ path: join(shots, "water-md.png") });
  await page.locator("#pause").click();
  await page.waitForFunction(() => !document.querySelector("#md").disabled, null, { timeout: 30_000 });

  // relax ethanol
  await page.locator("#preset").selectOption("ethanol");
  await page.waitForFunction(() => window.__demo.last?.mode === "single" && window.__demo.last.step === 0, null, { timeout: 30_000 });
  await page.locator("#relax").click();
  await page.waitForFunction(() => window.__demo.last?.mode === "relax" && window.__demo.last.fmax < 0.02, null, { timeout: 120_000 });
  d = await demo();
  check(d.error === null, `ethanol relaxed in ${d.last.step} steps, largest force ${d.last.fmax.toFixed(4)} eV/Å`);
  if (shots) await page.screenshot({ path: join(shots, "ethanol-relaxed.png") });

  // a periodic crystal
  await page.locator("#preset").selectOption("silicon");
  await page.waitForFunction(() => window.__demo.last?.step === 0 && window.__demo.frames > 0, null, { timeout: 30_000 });
  await page.waitForTimeout(500);
  if (shots) await page.screenshot({ path: join(shots, "silicon.png") });

  check(consoleErrors.length === 0, `no console errors${consoleErrors.length ? `: ${consoleErrors.join(" | ")}` : ""}`);
} finally {
  await browser.close();
  server.close();
}
