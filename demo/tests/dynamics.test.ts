import { describe, expect, it } from "vitest";
import {
  ACC,
  Fire,
  KB,
  gaussian,
  kineticEnergy,
  langevinStep,
  maxForce,
  maxwellBoltzmann,
  rng,
  temperature,
  type ForceFn,
} from "../src/dynamics";

/** Independent 3D harmonic wells, E = k/2 |x - x0|^2 (eV, Å). */
function harmonic(k: number, x0: Float64Array): ForceFn {
  return (x) => {
    const f = new Float64Array(x.length);
    let e = 0;
    for (let i = 0; i < x.length; i++) {
      const d = x[i] - x0[i];
      e += 0.5 * k * d * d;
      f[i] = -k * d;
    }
    return { energy: e, forces: f };
  };
}

describe("units", () => {
  it("1 amu at 1 Å/fs carries 51.82 eV", () => {
    // 1/2 m v^2 = 0.5 * 1.66054e-27 kg * (1e5 m/s)^2 / 1.602177e-19 J/eV
    expect(kineticEnergy(Float64Array.from([1, 0, 0]), [1])).toBeCloseTo(51.8213, 3);
    expect(1 / ACC).toBeCloseTo(103.6427, 3);
  });
});

describe("Maxwell-Boltzmann", () => {
  it("has the requested temperature and no net momentum", () => {
    const masses = Array.from({ length: 50 }, (_, i) => 1 + (i % 7) * 3);
    const v = maxwellBoltzmann(masses, 450, gaussian(rng(1)));
    expect(temperature(kineticEnergy(v, masses), masses.length)).toBeCloseTo(450, 8);
    for (let d = 0; d < 3; d++) {
      let p = 0;
      masses.forEach((m, i) => (p += m * v[3 * i + d]));
      expect(Math.abs(p)).toBeLessThan(1e-10);
    }
  });
});

describe("Langevin / velocity Verlet", () => {
  it("conserves energy without friction (harmonic oscillators)", () => {
    const n = 4;
    const masses = [1.008, 16.0, 12.0, 28.1];
    const x0 = new Float64Array(3 * n);
    const f = harmonic(5.0, x0);
    const x = Float64Array.from({ length: 3 * n }, (_, i) => 0.1 * Math.sin(i + 1));
    const e = f(x);
    const st = { positions: x, velocities: maxwellBoltzmann(masses, 300, gaussian(rng(2))), forces: e.forces, energy: e.energy };
    const e0 = st.energy + kineticEnergy(st.velocities, masses);
    let worst = 0;
    for (let s = 0; s < 2000; s++) {
      langevinStep(st, masses, { dt: 0.2, temperatureK: 300, friction: 0 }, f, gaussian(rng(3)));
      worst = Math.max(worst, Math.abs(st.energy + kineticEnergy(st.velocities, masses) - e0));
    }
    expect(worst / e0).toBeLessThan(2e-3);
  });

  it("thermalises free particles to the target temperature", () => {
    const n = 200;
    const masses = new Array(n).fill(10);
    const free: ForceFn = (x) => ({ energy: 0, forces: new Float64Array(x.length) });
    const st = { positions: new Float64Array(3 * n), velocities: new Float64Array(3 * n), forces: new Float64Array(3 * n), energy: 0 };
    const normal = gaussian(rng(4));
    let sum = 0;
    let count = 0;
    for (let s = 0; s < 3000; s++) {
      langevinStep(st, masses, { dt: 1, temperatureK: 600, friction: 0.05 }, free, normal);
      if (s > 500) {
        sum += kineticEnergy(st.velocities, masses);
        count++;
      }
    }
    // <E_kin> = 3/2 N kT (no momentum constraint here)
    const t = (2 * (sum / count)) / (3 * n * KB);
    expect(Math.abs(t - 600) / 600).toBeLessThan(0.03);
  });
});

describe("FIRE", () => {
  it("finds the minimum of harmonic wells", () => {
    const x0 = Float64Array.from([0.3, -0.2, 0.1, 1.0, 2.0, -1.0]);
    const f = harmonic(3.0, x0);
    const x = new Float64Array(6);
    const e = f(x);
    const st = { positions: x, forces: e.forces, energy: e.energy };
    const fire = new Fire(2);
    let k = 0;
    while (maxForce(st.forces) > 1e-4 && k++ < 2000) fire.step(st, f);
    expect(maxForce(st.forces)).toBeLessThan(1e-4);
    for (let i = 0; i < 6; i++) expect(st.positions[i]).toBeCloseTo(x0[i], 4);
  });
});
