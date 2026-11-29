/** Messages between the page and the simulation worker. */

import type { Pbc } from "./mlip";

export type Mode = "md" | "relax";

export interface Params {
  /** Time step (fs). */
  dt: number;
  /** Thermostat target (K). */
  temperatureK: number;
  /** Langevin thermostat on (false = NVE). */
  thermostat: boolean;
  /** f32 kernels instead of f64. */
  f32: boolean;
}

export interface SystemMsg {
  numbers: number[];
  positions: Float64Array;
  cell: number[];
  pbc: Pbc;
  /** Initial temperature for the velocities (K). */
  temperatureK: number;
}

export type ToWorker =
  | { type: "init"; wasmUrl: string }
  | { type: "system"; system: SystemMsg }
  | { type: "params"; params: Params }
  | { type: "run"; mode: Mode }
  | { type: "pause" }
  | { type: "single" };

export interface Stats {
  step: number;
  /** Simulated time (fs). */
  timeFs: number;
  epot: number;
  ekin: number;
  temperature: number;
  fmax: number;
  /** Wall time of the last energy + force call (ms). */
  msCompute: number;
  /** Calls per second, averaged over the last second. */
  stepsPerSecond: number;
  mode: Mode | "single";
}

export type FromWorker =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready"; models: string[]; simd128: boolean }
  | { type: "frame"; positions: Float64Array; stats: Stats }
  | { type: "stopped"; reason: "paused" | "converged" }
  | { type: "error"; message: string };
