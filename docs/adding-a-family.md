# Adding a model family

The steps for a new family `foo` (NequIP, Allegro, ...). `mace` is the worked
example for each of them.

## 1. Code generator: `codegen/mlip_codegen/foo/`

* `__init__.py` with the family interface. `mlip_codegen/mace/__init__.py`
  is the template:
  * `FAMILY = "foo"` and `FOUNDATION_MODELS`;
  * `detect(model) -> bool`: is this object (from `torch.load`) one of
    yours? It is used by `generate --family auto`;
  * `load(path)`;
  * `generate(model, name, out_dir, opts) -> Path`, which writes
    `out_dir/{model.rs, kernel.rs, weights.bin}`;
  * `add_arguments(parser)` / `options(args)` for your generator flags,
    named so that they do not clash with other families;
  * `test_models(models_dir) -> [(name, path)]`: small randomly
    initialised models that cover every code path of the generator.
* Add `"foo"` to `FAMILIES` in `mlip_codegen/__init__.py`.
* Put the weights in a `mlip_codegen.rust.Blob` and emit floats with
  `mlip_codegen.rust.f64`.
* Before writing any Rust, extract the parameters by probing, as
  `mace/extract.py` does, and write a NumPy reference that matches the
  framework module by module. See the rules in `docs/architecture.md`.

## 2. Family crate: `crates/mlip-foo/`

* `Cargo.toml`:
  * depend on `mlip-core` with `default-features = false`;
  * `parallel = ["mlip-core/parallel"]`.
* `build.rs`: copy `crates/mlip-mace/build.rs` and change the directory to
  `generated/foo` and the module bodies. It must:
  * honour `MLIP_GENERATED_DIR` and `MLIP_MODELS`;
  * emit one `pub mod <name>` per model plus
    `pub static MODELS: &[ModelEntry]`, with `family: crate::FAMILY`,
    `r_max`, `elements`, `weights`, `kernel` and `reference`.
* `src/lib.rs`:
  * `pub const FAMILY: &str = "foo";`;
  * `pub mod kern { pub use mlip_core::kern::*; ... }` and
    `pub use mlip_core::simd;`, if your generated code refers to
    `crate::kern` / `crate::simd`;
  * your descriptor types;
  * your reference engine;
  * `pub mod models { include!(concat!(env!("OUT_DIR"), "/models.rs")); }`.
* The kernel implements `mlip_core::KernelFn`. Its input is the
  receiver-grouped edge list described in `docs/architecture.md`. For SIMD
  and threads, use:
  * `simd::Isa` and `simd::gemm`;
  * `kern::Par` with `split_by_offsets` (static, edge-balanced partitions:
    deterministic per thread count);
  * `kern::buf` (pooled scratch arrays);
  * `kern::Timer` for the per-phase timings.

## 3. Register it

* `crates/mlip/Cargo.toml`:
  * add the optional dependency;
  * add the feature `foo = ["dep:mlip-foo"]`;
  * add `"mlip-foo?/parallel"` to `parallel`;
  * add it to `default` if it should be on by default.
* `crates/mlip/src/lib.rs`: chain `mlip_foo::MODELS` in `models()` and
  push `mlip_foo::FAMILY` in `families()`.
* `crates/mlip-python/Cargo.toml` and `crates/mlip-wasm/Cargo.toml`: add
  `foo = ["mlip/foo"]`.
* Add the crate to the workspace members in the root `Cargo.toml`.

`mlip_rs.Model(name)`, `Session`, `MlipCalculator`, the wasm C ABI and
`tests/test_wasm.py` then work for the new models unchanged.

## 4. Tests and CI

* `tests/foo/`: compare against the framework, following the gates of
  `tests/mace/`:
  * reference intermediates;
  * kernel energy and forces;
  * finite differences;
  * every ISA (`MLIP_ISA`) and f32;
  * invariances;
  * NVE for a physical model.
* `.github/workflows/ci.yml`: generate the family's test models and add
  them to a matrix group (or a group of their own).
* Write `docs/foo/` with the extraction findings and every measured
  decision.
