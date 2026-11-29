# Architecture

```
trained model (torch)                         generated/<family>/<name>/
        │  codegen/mlip_codegen/<family>/     ├── model.rs     structure as static data
        └────────────────────────────────────▶├── kernel.rs    the specialised kernel
                                              └── weights.bin  little-endian f64 blob
                                                        │ include! / include_bytes!
                                                        ▼
crates/mlip-core ◀── crates/mlip-<family> ◀── crates/mlip ◀── crates/mlip-python (mlip_rs, ASE)
 (runtime)            (family + registry)      (all families)  crates/mlip-wasm   (C ABI)
```

## The contract

A family registers each generated model as a `mlip_core::ModelEntry`:

| field | meaning |
| --- | --- |
| `name`, `family` | registry key; `family` is e.g. `"mace"` |
| `r_max` | cutoff (Å): the driver builds the neighbour list with it |
| `elements` | atomic numbers covered; the species index of an atom is the position of its Z here |
| `weights` | the model's parameter blob |
| `kernel: KernelFn` | the specialised kernel |
| `reference: Option<ReferenceFn>` | the family's straightforward engine, used to validate the kernel |

`KernelFn` takes the weights, positions, species indices and the edge list
grouped by receiver (CSR). The edges of receiver `j` are
`offsets[j]..offsets[j+1]`; for each edge it also receives the sender and
the Cartesian shift. It returns a `KernelOut`: energy, per-atom energies,
forces in eV/Å and per-phase timings. The kernel also gets `threads` and a
`Precision` (f64 or f32).

Any message-passing MLIP fits this signature: everything it needs from the
geometry is the set of edges within `r_max`. Atomic numbers, periodic
images, the neighbour search, skin reuse across MD steps and force units are
handled once, by the drivers in `mlip-core`:

* `compute`: fresh neighbour list, then the kernel;
* `compute_cached`: skin neighbour list kept in a `NeighborCache`;
* `compute_reference`: fresh neighbour list, then the reference engine.

## What is shared and what is not

**mlip-core** knows no architecture. It provides:

* `neighbor`: cell lists that give the same edge set as matscipy / ASE,
  for any cell and pbc;
* `verlet`: the skin list;
* `simd`: the `Isa` trait with AVX-512 / AVX2 / scalar / wasm SIMD128
  back-ends for f64 and f32, dispatched at run time (`MLIP_ISA`
  overrides), register-blocked GEMM, and vector `exp`, SiLU and its
  gradient;
* `kern`:
  * precision, timers and `KernelOut`;
  * the radial basis most equivariant MLIPs share (Bessel × polynomial
    cutoff, `edge_vector_grad`);
  * static, edge-balanced work partitions over rayon (`Par`): results are
    bit-identical for a fixed thread count;
  * pooled scratch buffers (`Buf`), which avoid first-touch page-fault
    contention between threads;
* `weights`: views of `include_bytes!` blobs.

**A family crate** (`mlip-mace`) owns:

* the descriptor types its `model.rs` is written in (`desc`);
* its reference engine (`generic`);
* its tuning knobs;
* its build script, which turns `generated/<family>/*` into a
  `MODELS: &[ModelEntry]` table.

The generated kernels refer to `crate::kern`, `crate::simd` and
`crate::desc`. The family crate re-exports the core modules under those
names, so generated code never names `mlip_core` directly.

**The facade** (`mlip`) re-exports `mlip-core` and chains every enabled
family's `MODELS`. Each family is a cargo feature. The Python and wasm
crates depend only on the facade, so they need no change when a family is
added.

## The code generator

`codegen/mlip_codegen` has one subpackage per family. Each one exposes:

* `FAMILY`;
* `detect(model)`, used by `generate --family auto`;
* `load(path)`;
* `generate(model, name, out_dir, opts)`;
* `add_arguments(parser)` / `options(args)` for its own generator flags;
* `test_models(models_dir)` and `FOUNDATION_MODELS`.

The CLI (`python -m mlip_codegen`) does nothing model-specific itself. The
shared helpers are `mlip_codegen.rust` (the weight `Blob`, which flushes
subnormal weights, and exact `f64` literals) and `mlip_codegen.systems`
(test structures).

## Rules every family follows

These are the rules the MACE family was built with; `docs/mace/` holds the
measurements behind them.

1. **Nothing guessed.** Component orderings, layouts and normalisation
   constants come from probing the trained model (unit inputs, least
   squares) and are checked to round-off.
2. **A NumPy reference first.** It is built from the extracted parameters
   alone and must match the training framework module by module (1e-12).
   The Rust reference engine transcribes it.
3. **The kernel is tested against the framework and the reference engine**
   on every ISA and in both precisions:
   * f64: energy within 1e-10 relative, forces within 1e-8 eV/Å, plus
     finite differences;
   * f32: within a measured budget.

   Invariance under rotation, translation and permutation is checked too,
   and so is NVE energy conservation for physical models.
4. **Every optimisation is measured on its own** (interleaved A/B, because
   the machine drifts) and kept only if it helps. Decisions are recorded
   in `docs/<family>/`.
5. **No run-time dependency beyond std and rayon** in the Rust crates, and
   no libtorch.
