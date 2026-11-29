/**
 * The demo's wasm module (demo/wasm/mlip.wasm, built by build-wasm.sh) gives
 * the native kernels' energies and forces for every preset structure
 * (tests/expected.json, written by make_structures.py with mlip_rs, f64).
 */
import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { MlipModule } from "../src/mlip";

const WASM = new URL("../wasm/mlip.wasm", import.meta.url);
const expected = JSON.parse(readFileSync(new URL("./expected.json", import.meta.url), "utf8"));
const presets = Object.keys(expected.cases);

describe.skipIf(!existsSync(WASM))("wasm module", async () => {
  const mod = existsSync(WASM) ? await MlipModule.instantiate(readFileSync(WASM)) : null;

  it("holds MACE-MP-0 small with SIMD128", () => {
    expect(mod!.models()).toEqual([expected.model]);
    expect(mod!.simd128).toBe(true);
  });

  for (const name of presets) {
    it(`${name}: f64 and f32 agree with the native kernels`, () => {
      const s = JSON.parse(readFileSync(new URL(`../public/structures/${name}.json`, import.meta.url), "utf8"));
      const ref = expected.cases[name];
      const n = s.numbers.length;
      for (const f32 of [false, true]) {
        const r = mod!.compute(0, s.numbers, s.positions, s.cell, s.pbc, f32);
        const [eTol, fTol] = f32 ? [5e-6 * n, 2e-4] : [1e-11 * Math.abs(ref.energy), 1e-9];
        expect(Math.abs(r.energy - ref.energy)).toBeLessThan(eTol);
        let worst = 0;
        for (let i = 0; i < 3 * n; i++) worst = Math.max(worst, Math.abs(r.forces[i] - ref.forces[i]));
        expect(worst).toBeLessThan(fTol);
      }
    });
  }

  it("reports an element the model does not cover", () => {
    // Z = 100 (fermium) is outside MACE-MP-0's 89 elements
    expect(() => mod!.compute(0, [100], [0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [false, false, false], false)).toThrow(/element/);
  });
});
