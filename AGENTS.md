# mlip-rs - Agent Instructions

Model-specialised Rust kernels for trained MLIPs; read `README.md` and
`docs/architecture.md` first.

## Rules

1. **Commit messages, PR titles and descriptions are in English.**
2. **Layer boundaries.**
   * `mlip-core` knows no model family.
   * A family crate (`mlip-mace`, ...) depends only on `mlip-core`.
   * `mlip-python` / `mlip-wasm` depend only on the `mlip` facade.
   * Generated code reaches the runtime through `crate::kern` /
     `crate::simd` / `crate::desc` re-exports in its family crate.
3. **Never guess** component orderings, tensor layouts or normalisation
   constants. Probe the trained model (unit inputs, least squares) and check
   the result to round-off. Report what cannot be pinned down instead of
   filling it in.
4. **Tests come with the change.** New generator paths, kernels and
   bindings are covered on every ISA (`MLIP_ISA=avx512|avx2|scalar`) and in
   f32. A generator option needs a `MODEL@tag` variant in CI, as
   `tests/mace/test_phase4_kernel.py::test_generator_variant_matches_generic`
   does for MACE.
5. **Performance changes are measured.** Use an interleaved A/B
   (`bench/ab.py`, `bench/final.py`; the VM drifts by 5-40 %) and keep the
   change only if it helps. Record the numbers in `docs/<family>/` or
   `bench/RESULTS.md`.
6. **Dependencies.**
   * Rust crates: std + rayon (+ PyO3 in `mlip-python`); write down the
     reason for anything else.
   * No libtorch at run time.
7. **Before pushing**, run:
   * `cargo fmt --all -- --check`;
   * `cargo clippy -p mlip-core -p mlip-mace -p mlip --all-targets -- -D warnings`;
   * `cargo test --release -p mlip-core -p mlip-mace -p mlip`;
   * `pytest -m "not slow"` with the extension built (see README).

   Check that CI (`.github/workflows/ci.yml`) is green.

New model family: follow `docs/adding-a-family.md` step by step.
