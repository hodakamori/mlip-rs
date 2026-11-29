# mlip-rs: model-specialised Rust kernels for machine-learned interatomic potentials

mlip-rs reads a trained MLIP and generates Rust source specialised to *that*
model: its dimensions, the sparsity of its tensor products, its weights. The
generated code computes energies and forces on the CPU (AVX-512, AVX2,
scalar) and in wasm32 (SIMD128), in f64 or f32, without libtorch or PyTorch at
run time. Every model of every family compiled in sits behind one registry,
reachable from Rust, Python / ASE and a plain C ABI in wasm.

| family | trained with | supported | status |
| ------ | ------------ | --------- | ------ |
| `mace` | [mace-torch](https://github.com/ACEsuit/mace) 0.3.17 | `MACE` / `ScaleShiftMACE`, `RealAgnosticInteractionBlock` or `RealAgnosticResidualInteractionBlock` first block, Bessel × polynomial cutoff, SiLU gates, one head | energies to 1e-14 and forces to 1e-13 eV/Å of mace-torch; MACE-MP-0 small / medium, MACE-OFF23 small ([docs/mace/](docs/mace/)) |

Other families (NequIP, Allegro, ...) plug in as their own crate and
code-generator subpackage: see [docs/adding-a-family.md](docs/adding-a-family.md).

Speed of the `mace` family on a 4-core VM ([bench/RESULTS.md](bench/RESULTS.md)):

* In f64, 16–23× faster than mace-torch at 1 thread and 19–30× at 4
  threads.
* In f32, 32–70× faster.
* Memory is at most 1.05 GB where mace-torch runs out of 15 GB.

## Browser demo

[`demo/`](demo/) runs MACE-MP-0 small entirely in the browser. The kernels
are compiled to WebAssembly SIMD128 and run in a Web Worker; the structure is
drawn with megane. The page offers MD, relaxation and your own XYZ files,
with nothing to install. It is published at
**https://hodakamori.github.io/mlip-rs/** (GitHub Pages, on every push to
`main`; an S3 + CloudFront deployment is available as a manual workflow). In the
browser one evaluation takes 2.5× as long as natively on one thread, and
it is still 6–11× faster than mace-torch on the CPU.

## Layout

| path | what |
| ---- | ---- |
| `crates/mlip-core` | model-independent runtime: neighbour list, skin list, SIMD back-ends, GEMM, threads, buffer pools, the [`ModelEntry`](crates/mlip-core/src/lib.rs) contract and drivers |
| `crates/mlip-mace` | the MACE family: descriptor types, reference engine, generated models (`generated/mace/*`) |
| `crates/mlip` | one registry over every family compiled in (cargo features `mace`, ...) |
| `crates/mlip-python` | PyO3 module `mlip_rs` + ASE calculator `MlipCalculator` |
| `crates/mlip-wasm` | wasm32 module with a C ABI (`mlip_compute`, ...) |
| `demo/` | the browser demo (Vite + TypeScript, megane renderer) |
| `deploy/terraform` | optional S3 + CloudFront hosting of the demo (manual workflow) |
| `codegen/mlip_codegen` | Python: `mace/` extracts mace-torch models, NumPy reference, Rust generator; shared helpers |
| `generated/<family>/<model>/` | generated sources + weight blobs (not committed) |
| `tests/` | pytest: `tests/mace/` against mace-torch; `tests/test_wasm.py` for every family |
| `bench/` | benchmark scripts and [`RESULTS.md`](bench/RESULTS.md) |
| `docs/` | [architecture](docs/architecture.md), [adding a family](docs/adding-a-family.md), per-family notes and measured decisions |

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python mace-torch==0.3.17 ase pytest maturin
bash scripts/fetch_models.sh                                   # MACE-MP-0 small/medium, MACE-OFF23 small

# one model: family detected from the file
PYTHONPATH=codegen .venv/bin/python -m mlip_codegen generate models/mace-off23-small.model --name mace-off23-small
# or every test model (+ the downloaded foundation models)
PYTHONPATH=codegen .venv/bin/python -m mlip_codegen test-models --foundation

(cd crates/mlip-python && VIRTUAL_ENV=$PWD/../../.venv maturin develop --release --uv)
.venv/bin/python -m pytest -m "not slow"
```

`MLIP_MODELS=a,b` restricts which generated models are compiled in.

```python
from mlip_rs.calculator import MlipCalculator

atoms.calc = MlipCalculator("mace-off23-small", threads=0, dtype="float64")  # threads=0: every core
atoms.get_potential_energy(), atoms.get_forces()
```

From Rust, `mlip::find_model(name)` and `mlip::compute(...)`. For wasm32:

```bash
RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p mlip-wasm --target wasm32-unknown-unknown
```

`torch` and the family's training package are needed only to extract a model
and to validate against it. A model the extractor does not support is
rejected with an explicit error.

## Environment variables

| variable | effect |
| -------- | ------ |
| `MLIP_MODELS` | comma-separated model names to compile in (default: everything under `generated/`) |
| `MLIP_GENERATED_DIR` | root of the generated sources (default `generated/`) |
| `MLIP_ISA` | force `scalar`, `avx2` or `avx512` instead of the run-time choice |
| `MLIP_MACE_FUSED_BYTES` | block size of MACE's fused last layer (default 2 MB) |
| `MLIP_KEEP_SUBNORMALS` | codegen: keep subnormal weights (for A/B measurements only) |
| `MLIP_REQUIRE_FOUNDATION` | tests: fail instead of skipping when a foundation model is missing |

## History

The MACE family was built in phases, each with a pass criterion checked
against mace-torch:

| phase | what | criterion |
| ---: | --- | --- |
| 0 | environment and test models | |
| 1 | NumPy forward from the extracted parameters alone | every module within 1e-12 |
| 2 | Rust energy (f64) | within 1e-10 relative |
| 3 | forces by a hand-written backward pass | within 1e-8 eV/Å |
| 4 | optimisations, measured one at a time | |
| 5 | PyO3 ASE calculator, wasm32 with SIMD128 | |

The record of each phase is in `docs/mace/`. The work began as `mace/` in
[megane](https://github.com/megane-labs/megane); its history was carried
over.
