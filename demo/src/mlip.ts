/**
 * Thin wrapper over the C ABI of `crates/mlip-wasm` (no wasm-bindgen glue).
 *
 * Works wherever WebAssembly does: a Web Worker in the demo, Node in the
 * tests. Units are those of mlip-rs: Å for positions and the cell, eV for
 * energies, eV/Å for forces.
 */

interface Exports {
  memory: WebAssembly.Memory;
  mlip_alloc(bytes: number): number;
  mlip_free(ptr: number, bytes: number): void;
  mlip_n_models(): number;
  mlip_model_name(i: number, out: number, cap: number): number;
  mlip_simd128(): number;
  mlip_compute(
    model: number,
    n: number,
    positions: number,
    numbers: number,
    cell: number,
    pbc: number,
    f32: number,
    energy: number,
    forces: number,
  ): number;
}

export interface Evaluation {
  /** Total energy (eV). */
  energy: number;
  /** Forces (eV/Å), `[x0, y0, z0, x1, ...]`. */
  forces: Float64Array;
  /** Wall time of the wasm call (ms). */
  ms: number;
}

export type Pbc = [boolean, boolean, boolean];

/** One block of linear memory, reallocated only when it must grow. */
class Block {
  ptr = 0;
  bytes = 0;
  constructor(private readonly ex: Exports) {}
  reserve(bytes: number): number {
    if (bytes > this.bytes) {
      if (this.ptr) this.ex.mlip_free(this.ptr, this.bytes);
      this.bytes = Math.max(bytes, 64);
      this.ptr = this.ex.mlip_alloc(this.bytes);
    }
    return this.ptr;
  }
}

export class MlipModule {
  private readonly blocks: Record<"pos" | "num" | "cell" | "energy" | "forces", Block>;

  private constructor(private readonly ex: Exports) {
    this.blocks = {
      pos: new Block(ex),
      num: new Block(ex),
      cell: new Block(ex),
      energy: new Block(ex),
      forces: new Block(ex),
    };
  }

  static async instantiate(bytes: BufferSource): Promise<MlipModule> {
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new MlipModule(instance.exports as unknown as Exports);
  }

  /** Whether the module was built with the SIMD128 kernels. */
  get simd128(): boolean {
    return this.ex.mlip_simd128() === 1;
  }

  /** Names of the models compiled into the module, by index. */
  models(): string[] {
    const out: string[] = [];
    const buf = this.ex.mlip_alloc(256);
    for (let i = 0; i < this.ex.mlip_n_models(); i++) {
      const len = this.ex.mlip_model_name(i, buf, 256);
      out.push(new TextDecoder().decode(new Uint8Array(this.ex.memory.buffer, buf, Math.min(len, 256))));
    }
    this.ex.mlip_free(buf, 256);
    return out;
  }

  /**
   * Energy and forces of one configuration with model `model` (an index into
   * {@link models}). `f32` selects the f32 kernels.
   */
  compute(
    model: number,
    numbers: ArrayLike<number>,
    positions: ArrayLike<number>,
    cell: ArrayLike<number>,
    pbc: Pbc,
    f32: boolean,
  ): Evaluation {
    const n = numbers.length;
    if (positions.length !== 3 * n) throw new Error(`${positions.length} coordinates for ${n} atoms`);
    if (cell.length !== 9) throw new Error("the cell needs 9 entries");
    const b = this.blocks;
    // reserve everything first: an allocation may grow (and detach) memory
    const pPos = b.pos.reserve(24 * n);
    const pNum = b.num.reserve(4 * n);
    const pCell = b.cell.reserve(72);
    const pE = b.energy.reserve(8);
    const pF = b.forces.reserve(24 * n);
    const mem = this.ex.memory.buffer;
    new Float64Array(mem, pPos, 3 * n).set(positions);
    new Uint32Array(mem, pNum, n).set(numbers);
    new Float64Array(mem, pCell, 9).set(cell);
    const bits = (pbc[0] ? 1 : 0) | (pbc[1] ? 2 : 0) | (pbc[2] ? 4 : 0);
    const t0 = performance.now();
    const rc = this.ex.mlip_compute(model, n, pPos, pNum, pCell, bits, f32 ? 1 : 0, pE, pF);
    const ms = performance.now() - t0;
    if (rc === 1) throw new Error(`no model with index ${model}`);
    if (rc === 2) throw new Error("the structure contains an element this model does not cover");
    if (rc !== 0) throw new Error(`mlip_compute failed (${rc})`);
    const after = this.ex.memory.buffer; // the call itself may have grown memory
    return {
      energy: new Float64Array(after, pE, 1)[0],
      forces: new Float64Array(after, pF, 3 * n).slice(),
      ms,
    };
  }
}

/**
 * Download the module with progress (`loaded` / `total` bytes; `total` is 0
 * when the server sends no length) and instantiate it.
 */
export async function loadModule(
  url: string,
  onProgress?: (loaded: number, total: number) => void,
): Promise<MlipModule> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  // with Content-Encoding the length is the compressed one: progress is approximate
  const total = Number(res.headers.get("content-length") ?? 0);
  if (!res.body) return MlipModule.instantiate(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress?.(loaded, total);
  }
  const bytes = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    bytes.set(c, off);
    off += c.length;
  }
  return MlipModule.instantiate(bytes);
}
