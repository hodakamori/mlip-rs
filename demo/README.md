# Browser demo: MACE without installing anything

A static page that runs MACE-MP-0 small (MIT licence) entirely in the browser.

* `crates/mlip-wasm`, built with the SIMD128 kernels, computes energies and
  forces in a Web Worker (`src/worker.ts`).
* MD (Langevin BAOAB or NVE) and FIRE relaxation run in TypeScript on top of
  the wasm module (`src/dynamics.ts`).
* [megane](https://github.com/megane-labs/megane) (`megane-viewer`) draws
  the structure.
* No structure leaves the page.

Published at **https://hodakamori.github.io/mlip-rs/** by
`.github/workflows/deploy-pages.yml` on every push to `main`. The workflow
builds the kernels from the trained model, runs the tests below, and
deploys only if they pass. The page works under any path (`base: "./"`).

`.github/workflows/deploy-demo.yml` (manual) serves the same build from a
private S3 bucket behind CloudFront instead (`deploy/terraform`, the same
layout as megane's demo; `mlip-rs.tech-office-mori.com`). It needs the
`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` repository secrets.

## Build and run locally

```bash
# from the repository root, once: models + kernels (see the main README for the venv)
bash scripts/fetch_models.sh
PYTHONPATH=codegen .venv/bin/python -m mlip_codegen generate models/mace-mp-0-small.model --name mace-mp-0-small
bash demo/build-wasm.sh          # -> demo/wasm/mlip.wasm (~33 MB)

cd demo
npm ci
npm run dev                      # http://localhost:5173
npm test                         # unit tests; the wasm module vs the native energies
npm run build && npm run e2e     # headless Chromium against dist/ (E2E_BASE=/mlip-rs/ as on Pages)
```

## Measured speed

One energy + force evaluation, f32 kernels, Chromium 158, one thread, on the
4-core VM of `bench/RESULTS.md`:

| preset | atoms | ms per evaluation |
| ------ | ----: | ----------------: |
| ethanol (vacuum) | 9 | 4–10 |
| silicon (periodic) | 64 | 51 |
| water (periodic) | 48 | 62–69 |
| copper (periodic) | 108 | 133 |

## Files

| file | what |
| ---- | ---- |
| `src/mlip.ts` | wrapper over the wasm C ABI (`mlip_compute`, ...); also used by the Node tests |
| `src/worker.ts` | owns the module and the dynamics state; posts every step's positions |
| `src/dynamics.ts` | units, Maxwell-Boltzmann, BAOAB Langevin / velocity Verlet, FIRE |
| `src/structure.ts` | presets, XYZ / extended XYZ (cell, pbc), display bonds, per-molecule wrapping |
| `src/main.ts` | page: controls, readout, energy chart, megane renderer |
| `make_structures.py` | writes the presets (relaxed with the native kernels), `src/elements.ts` (from ASE's tables) and `tests/expected.json` (native energies and forces) |
| `e2e/demo.e2e.mjs` | serves `dist/` (wasm gzip-encoded, as deployed) and checks the page in headless Chromium |

MACE-OFF23 is not included: its licence (ASL, academic non-commercial) does
not allow redistributing its weights on a public site.
