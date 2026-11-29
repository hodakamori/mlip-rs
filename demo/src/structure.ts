/** Structures: presets, XYZ / extended XYZ files, bonds and display wrapping. */

import { COVALENT_RADII, SYMBOLS } from "./elements";
import type { Pbc } from "./mlip";

export interface Structure {
  title: string;
  note?: string;
  numbers: number[];
  /** Å, `[x0, y0, z0, x1, ...]` */
  positions: Float64Array;
  /** Rows are the cell vectors (Å), row-major 3x3; zeros without a cell. */
  cell: number[];
  pbc: Pbc;
  temperature?: number;
  timestep_fs?: number;
}

export function fromJson(d: {
  title: string;
  note?: string;
  numbers: number[];
  positions: number[];
  cell: number[];
  pbc: boolean[];
  temperature?: number;
  timestep_fs?: number;
}): Structure {
  return {
    ...d,
    positions: Float64Array.from(d.positions),
    pbc: [Boolean(d.pbc[0]), Boolean(d.pbc[1]), Boolean(d.pbc[2])],
  };
}

const BY_SYMBOL = new Map(SYMBOLS.map((s, z) => [s.toLowerCase(), z]));

function atomicNumber(token: string): number {
  if (/^\d+$/.test(token)) return Number(token);
  const z = BY_SYMBOL.get(token.toLowerCase());
  if (!z) throw new Error(`unknown element "${token}"`);
  return z;
}

/**
 * Parse the first frame of an XYZ file. Extended XYZ is understood as far as
 * the cell goes: `Lattice="ax ay az bx by bz cx cy cz"` and `pbc="T T T"`
 * on the comment line (a lattice without `pbc` is periodic in 3D). Columns
 * 2-4 are the Cartesian positions.
 */
export function parseXYZ(text: string, title = "XYZ file"): Structure {
  const lines = text.split(/\r?\n/);
  const n = Number(lines[0]?.trim());
  if (!Number.isInteger(n) || n <= 0) throw new Error("the first line must be the number of atoms");
  const comment = lines[1] ?? "";
  const numbers: number[] = [];
  const positions = new Float64Array(3 * n);
  for (let i = 0; i < n; i++) {
    const line = lines[i + 2]?.trim();
    if (!line) throw new Error(`expected ${n} atom lines, found ${i}`);
    const t = line.split(/\s+/);
    if (t.length < 4) throw new Error(`line ${i + 3}: expected "element x y z"`);
    numbers.push(atomicNumber(t[0]));
    for (let d = 0; d < 3; d++) {
      const v = Number(t[d + 1]);
      if (!Number.isFinite(v)) throw new Error(`line ${i + 3}: bad coordinate "${t[d + 1]}"`);
      positions[3 * i + d] = v;
    }
  }
  let cell = new Array(9).fill(0);
  let pbc: Pbc = [false, false, false];
  const lat = /Lattice\s*=\s*"([^"]+)"/i.exec(comment);
  if (lat) {
    const v = lat[1].trim().split(/\s+/).map(Number);
    if (v.length !== 9 || v.some((x) => !Number.isFinite(x))) throw new Error("Lattice needs 9 numbers");
    cell = v;
    pbc = [true, true, true];
    const p = /pbc\s*=\s*"([^"]+)"/i.exec(comment);
    if (p) {
      const f = p[1].trim().split(/\s+/).map((s) => /^(t|true|1)$/i.test(s));
      if (f.length === 3) pbc = [f[0], f[1], f[2]];
    }
  }
  return { title, numbers, positions, cell, pbc };
}

/** Elements drawn with bonds (non-metals and metalloids); everything else is drawn as spheres only. */
const BONDED = new Set([1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 52, 53]);

/**
 * Bonds for display: pairs closer than `scale` x the sum of covalent radii,
 * both elements bonded kinds, in the given (displayed) coordinates.
 */
export function bonds(numbers: ArrayLike<number>, positions: ArrayLike<number>, scale = 1.2): Uint32Array {
  const out: number[] = [];
  const n = numbers.length;
  for (let i = 0; i < n; i++) {
    if (!BONDED.has(numbers[i])) continue;
    const ri = COVALENT_RADII[numbers[i]] ?? 1.5;
    for (let j = i + 1; j < n; j++) {
      if (!BONDED.has(numbers[j])) continue;
      if (numbers[i] === 1 && numbers[j] === 1) continue;
      const cut = scale * (ri + (COVALENT_RADII[numbers[j]] ?? 1.5));
      const dx = positions[3 * i] - positions[3 * j];
      const dy = positions[3 * i + 1] - positions[3 * j + 1];
      const dz = positions[3 * i + 2] - positions[3 * j + 2];
      if (dx * dx + dy * dy + dz * dz < cut * cut) out.push(i, j);
    }
  }
  return Uint32Array.from(out);
}

function inverse3(m: number[]): number[] | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (Math.abs(det) < 1e-12) return null;
  return [
    (e * i - f * h) / det,
    (c * h - b * i) / det,
    (b * f - c * e) / det,
    (f * g - d * i) / det,
    (a * i - c * g) / det,
    (c * d - a * f) / det,
    (d * h - e * g) / det,
    (b * g - a * h) / det,
    (a * e - b * d) / det,
  ];
}

/**
 * Positions for display: each molecule (connected by `bondPairs`, computed
 * on unwrapped coordinates) is shifted by whole cell vectors so that its
 * centroid lies inside the cell, along the periodic directions. Dynamics keep
 * continuous (unwrapped) coordinates; only the picture is wrapped, so no
 * molecule is ever drawn torn across the box.
 */
export function wrapForDisplay(positions: Float64Array, bondPairs: Uint32Array, cell: number[], pbc: Pbc): Float32Array {
  const n = positions.length / 3;
  const out = Float32Array.from(positions);
  const inv = inverse3(cell);
  if (!inv || !(pbc[0] || pbc[1] || pbc[2])) return out;
  // connected components (union-find)
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (i: number): number => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (let k = 0; k < bondPairs.length; k += 2) parent[find(bondPairs[k])] = find(bondPairs[k + 1]);
  const sums = new Map<number, [number, number, number, number]>();
  for (let i = 0; i < n; i++) {
    const r = find(i);
    const s = sums.get(r) ?? [0, 0, 0, 0];
    s[0] += positions[3 * i];
    s[1] += positions[3 * i + 1];
    s[2] += positions[3 * i + 2];
    s[3] += 1;
    sums.set(r, s);
  }
  const shift = new Map<number, [number, number, number]>();
  for (const [r, s] of sums) {
    const c = [s[0] / s[3], s[1] / s[3], s[2] / s[3]];
    const t = [0, 0, 0];
    for (let d = 0; d < 3; d++) {
      // fractional coordinate along cell vector d: f = c . inv[:, d]
      const f = c[0] * inv[d] + c[1] * inv[3 + d] + c[2] * inv[6 + d];
      const k = pbc[d] ? Math.floor(f) : 0;
      for (let x = 0; x < 3; x++) t[x] -= k * cell[3 * d + x];
    }
    shift.set(r, [t[0], t[1], t[2]]);
  }
  for (let i = 0; i < n; i++) {
    const t = shift.get(find(i))!;
    for (let x = 0; x < 3; x++) out[3 * i + x] += t[x];
  }
  return out;
}

export function formula(numbers: number[]): string {
  const count = new Map<number, number>();
  for (const z of numbers) count.set(z, (count.get(z) ?? 0) + 1);
  return [...count.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([z, k]) => `${SYMBOLS[z]}${k > 1 ? k : ""}`)
    .join("");
}
