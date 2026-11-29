/**
 * Simulation worker: owns the wasm module and the dynamics state, so the page
 * stays responsive while the kernels run. One energy + force call per step;
 * every step's positions are posted to the page, which draws the latest.
 */

import {
  Fire,
  gaussian,
  kineticEnergy,
  langevinStep,
  maxForce,
  maxwellBoltzmann,
  rng,
  temperature,
  type Evaluated,
} from "./dynamics";
import { MASSES } from "./elements";
import { loadModule, type MlipModule, type Pbc } from "./mlip";
import type { FromWorker, Mode, Params, Stats, ToWorker } from "./protocol";

/** Langevin friction (1/fs) when the thermostat is on: a 100 fs relaxation time. */
const FRICTION = 0.01;
/** Relaxation stops at this largest force (eV/Å). */
const FMAX = 0.02;

let mod: MlipModule | null = null;
const MODEL = 0; // the demo module holds one model

let params: Params = { dt: 1, temperatureK: 300, thermostat: true, f32: true };
let sys: { numbers: number[]; masses: number[]; cell: number[]; pbc: Pbc } | null = null;
let state: { positions: Float64Array; velocities: Float64Array; forces: Float64Array; energy: number } | null = null;
let step = 0;
let timeFs = 0;
let lastMs = 0;
let running: Mode | null = null;
/** A step loop is alive (possibly between two steps): never start a second one. */
let looping = false;
let fire: Fire | null = null;
const normal = gaussian(rng(12345));
const stamps: number[] = [];

const post = (m: FromWorker, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

function evaluate(positions: Float64Array): Evaluated {
  if (!mod || !sys) throw new Error("no system loaded");
  const r = mod.compute(MODEL, sys.numbers, positions, sys.cell, sys.pbc, params.f32);
  lastMs = r.ms;
  const now = performance.now();
  stamps.push(now);
  while (stamps.length && stamps[0] < now - 1000) stamps.shift();
  return r;
}

function frame(mode: Stats["mode"]) {
  if (!state || !sys) return;
  const ekin = kineticEnergy(state.velocities, sys.masses);
  const stats: Stats = {
    step,
    timeFs,
    epot: state.energy,
    ekin,
    temperature: temperature(ekin, sys.numbers.length),
    fmax: maxForce(state.forces),
    msCompute: lastMs,
    stepsPerSecond:
      mode !== "single" && stamps.length > 1 ? (stamps.length - 1) / ((stamps[stamps.length - 1] - stamps[0]) / 1000) : 0,
    mode,
  };
  const positions = state.positions.slice();
  post({ type: "frame", positions, stats }, [positions.buffer]);
}

async function loop() {
  looping = true;
  try {
    await steps();
  } finally {
    looping = false;
  }
}

async function steps() {
  while (running && state && sys) {
    const mode = running;
    try {
      if (mode === "md") {
        langevinStep(
          state,
          sys.masses,
          { dt: params.dt, temperatureK: params.temperatureK, friction: params.thermostat ? FRICTION : 0 },
          evaluate,
          normal,
        );
        timeFs += params.dt;
      } else {
        fire ??= new Fire(sys.numbers.length);
        fire.step(state, evaluate);
      }
      step += 1;
      frame(mode);
      if (mode === "relax" && maxForce(state.forces) < FMAX) {
        running = null;
        fire = null;
        post({ type: "stopped", reason: "converged" });
        return;
      }
    } catch (e) {
      running = null;
      post({ type: "error", message: e instanceof Error ? e.message : String(e) });
      return;
    }
    // let the page's messages (pause, parameter changes) in between steps
    await new Promise((r) => setTimeout(r, 0));
  }
}

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  try {
    switch (m.type) {
      case "init": {
        mod = await loadModule(m.wasmUrl, (loaded, total) => post({ type: "progress", loaded, total }));
        post({ type: "ready", models: mod.models(), simd128: mod.simd128 });
        break;
      }
      case "system": {
        running = null;
        fire = null;
        const s = m.system;
        sys = { numbers: s.numbers, masses: s.numbers.map((z) => MASSES[z]), cell: s.cell, pbc: s.pbc };
        const positions = Float64Array.from(s.positions);
        const e = evaluate(positions);
        state = {
          positions,
          velocities: maxwellBoltzmann(sys.masses, s.temperatureK, normal),
          forces: e.forces,
          energy: e.energy,
        };
        step = 0;
        timeFs = 0;
        stamps.length = 0;
        frame("single");
        break;
      }
      case "params": {
        const refresh = state && m.params.f32 !== params.f32;
        params = m.params;
        if (refresh && state && !running) {
          const e = evaluate(state.positions);
          state.forces = e.forces;
          state.energy = e.energy;
          frame("single");
        }
        break;
      }
      case "run": {
        if (running === m.mode) break;
        running = m.mode;
        if (m.mode !== "relax") fire = null;
        if (!looping) void loop();
        break;
      }
      case "pause": {
        if (running) post({ type: "stopped", reason: "paused" });
        running = null;
        break;
      }
      case "single": {
        if (!state) break;
        const e = evaluate(state.positions);
        state.forces = e.forces;
        state.energy = e.energy;
        frame("single");
        break;
      }
    }
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e) });
  }
};
