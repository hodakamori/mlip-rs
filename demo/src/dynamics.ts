/**
 * Molecular dynamics and relaxation on top of any energy + force function.
 *
 * Units: Å, fs, amu, eV, K. Forces in eV/Å give accelerations in
 * Å/fs² through {@link ACC}.
 */

/** 1 eV/(Å·amu) in Å/fs². */
export const ACC = 9.648533212e-3;
/** Boltzmann constant (eV/K). */
export const KB = 8.617333262e-5;

export interface Evaluated {
  energy: number;
  forces: Float64Array;
}
export type ForceFn = (positions: Float64Array) => Evaluated;

/** Deterministic PRNG (mulberry32) so that runs can be reproduced. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal deviates (Box-Muller). */
export function gaussian(uniform: () => number): () => number {
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const s = spare;
      spare = null;
      return s;
    }
    let u = 0;
    while (u === 0) u = uniform();
    const r = Math.sqrt(-2 * Math.log(u));
    const th = 2 * Math.PI * uniform();
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
}

/** Kinetic energy (eV) of velocities in Å/fs. */
export function kineticEnergy(velocities: Float64Array, masses: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < masses.length; i++) {
    const v2 = velocities[3 * i] ** 2 + velocities[3 * i + 1] ** 2 + velocities[3 * i + 2] ** 2;
    s += masses[i] * v2;
  }
  return (0.5 * s) / ACC;
}

/** Degrees of freedom left after removing the centre-of-mass motion. */
export function degreesOfFreedom(nAtoms: number): number {
  return Math.max(1, 3 * nAtoms - 3);
}

export function temperature(ekin: number, nAtoms: number): number {
  return (2 * ekin) / (degreesOfFreedom(nAtoms) * KB);
}

/** Remove the centre-of-mass velocity. */
export function zeroMomentum(velocities: Float64Array, masses: ArrayLike<number>): void {
  const p = [0, 0, 0];
  let m = 0;
  for (let i = 0; i < masses.length; i++) {
    for (let d = 0; d < 3; d++) p[d] += masses[i] * velocities[3 * i + d];
    m += masses[i];
  }
  for (let i = 0; i < masses.length; i++) for (let d = 0; d < 3; d++) velocities[3 * i + d] -= p[d] / m;
}

/** Maxwell-Boltzmann velocities (Å/fs) at `temperatureK`, zero total momentum, rescaled to exactly `temperatureK`. */
export function maxwellBoltzmann(masses: ArrayLike<number>, temperatureK: number, normal: () => number): Float64Array {
  const n = masses.length;
  const v = new Float64Array(3 * n);
  if (temperatureK <= 0 || n === 0) return v;
  for (let i = 0; i < n; i++) {
    const s = Math.sqrt((KB * temperatureK * ACC) / masses[i]);
    for (let d = 0; d < 3; d++) v[3 * i + d] = s * normal();
  }
  zeroMomentum(v, masses);
  const t = temperature(kineticEnergy(v, masses), n);
  if (t > 0) {
    const f = Math.sqrt(temperatureK / t);
    for (let k = 0; k < v.length; k++) v[k] *= f;
  }
  return v;
}

export interface MdParams {
  /** Time step (fs). */
  dt: number;
  /** Thermostat target (K). */
  temperatureK: number;
  /** Langevin friction (1/fs); 0 = NVE (velocity Verlet). */
  friction: number;
}

/**
 * One BAOAB Langevin step (Leimkuhler-Matthews), velocity Verlet when the
 * friction is 0. `state.forces` must hold the forces at `state.positions`;
 * on return everything refers to the new positions.
 */
export function langevinStep(
  state: { positions: Float64Array; velocities: Float64Array; forces: Float64Array; energy: number },
  masses: ArrayLike<number>,
  p: MdParams,
  forceFn: ForceFn,
  normal: () => number,
): void {
  const { positions: x, velocities: v } = state;
  const n = masses.length;
  const h = 0.5 * p.dt;
  for (let i = 0; i < n; i++) {
    const a = ACC / masses[i];
    for (let d = 0; d < 3; d++) {
      const k = 3 * i + d;
      v[k] += h * a * state.forces[k]; // B
      x[k] += h * v[k]; // A
    }
  }
  if (p.friction > 0) {
    // O: exact Ornstein-Uhlenbeck update
    const c1 = Math.exp(-p.friction * p.dt);
    const c2 = Math.sqrt(1 - c1 * c1);
    for (let i = 0; i < n; i++) {
      const s = c2 * Math.sqrt((KB * p.temperatureK * ACC) / masses[i]);
      for (let d = 0; d < 3; d++) v[3 * i + d] = c1 * v[3 * i + d] + s * normal();
    }
  }
  for (let k = 0; k < 3 * n; k++) x[k] += h * v[k]; // A
  const e = forceFn(x);
  state.forces = e.forces;
  state.energy = e.energy;
  for (let i = 0; i < n; i++) {
    const a = ACC / masses[i];
    for (let d = 0; d < 3; d++) v[3 * i + d] += h * a * e.forces[3 * i + d]; // B
  }
}

export function maxForce(forces: Float64Array): number {
  let m = 0;
  for (let i = 0; i < forces.length; i += 3) {
    m = Math.max(m, Math.hypot(forces[i], forces[i + 1], forces[i + 2]));
  }
  return m;
}

/**
 * FIRE minimiser (Bitzek et al., PRL 97, 170201 (2006)) with the usual
 * parameters; positions only, unit masses. `dt` and `dtMax` in fs-like units
 * of the integrator, step length capped at `maxStep` Å.
 */
export class Fire {
  private v: Float64Array;
  private dt: number;
  private alpha = 0.1;
  private nPositive = 0;
  constructor(
    n: number,
    dt = 0.1,
    private readonly dtMax = 1.0,
    private readonly maxStep = 0.2,
  ) {
    this.v = new Float64Array(3 * n);
    this.dt = dt;
  }

  /** One step; `state.forces` / `state.energy` refer to `state.positions` before and after. */
  step(state: { positions: Float64Array; forces: Float64Array; energy: number }, forceFn: ForceFn): void {
    const f = state.forces;
    const v = this.v;
    let vf = 0;
    let vv = 0;
    let ff = 0;
    for (let k = 0; k < f.length; k++) {
      vf += v[k] * f[k];
      vv += v[k] * v[k];
      ff += f[k] * f[k];
    }
    if (vf > 0) {
      const s = Math.sqrt(vv / Math.max(ff, 1e-300));
      for (let k = 0; k < v.length; k++) v[k] = (1 - this.alpha) * v[k] + this.alpha * s * f[k];
      if (++this.nPositive > 5) {
        this.dt = Math.min(this.dt * 1.1, this.dtMax);
        this.alpha *= 0.99;
      }
    } else {
      v.fill(0);
      this.dt *= 0.5;
      this.alpha = 0.1;
      this.nPositive = 0;
    }
    // Euler step with the step length capped
    let longest = 0;
    for (let k = 0; k < v.length; k++) v[k] += this.dt * f[k];
    for (let i = 0; i < v.length; i += 3) longest = Math.max(longest, this.dt * Math.hypot(v[i], v[i + 1], v[i + 2]));
    const scale = longest > this.maxStep ? this.maxStep / longest : 1;
    for (let k = 0; k < v.length; k++) state.positions[k] += scale * this.dt * v[k];
    const e = forceFn(state.positions);
    state.forces = e.forces;
    state.energy = e.energy;
  }
}
