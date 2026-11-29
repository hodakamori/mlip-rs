#!/usr/bin/env bash
# Build the demo's WebAssembly module (MACE-MP-0 small, SIMD128 kernels) into
# demo/wasm/mlip.wasm. The kernels must have been generated first:
#   bash scripts/fetch_models.sh
#   PYTHONPATH=codegen .venv/bin/python -m mlip_codegen generate models/mace-mp-0-small.model --name mace-mp-0-small
# MACE-OFF23 is not used here: its licence (ASL, academic non-commercial)
# does not allow redistributing its weights on a public site.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f generated/mace/mace-mp-0-small/model.rs ]]; then
  echo "generated/mace/mace-mp-0-small is missing: generate the kernels first (see the comment in $0)" >&2
  exit 1
fi
MLIP_MODELS=mace-mp-0-small RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --profile wasm -p mlip-wasm --target wasm32-unknown-unknown
mkdir -p demo/wasm
cp target/wasm32-unknown-unknown/wasm/mlip_wasm.wasm demo/wasm/mlip.wasm
ls -l demo/wasm/mlip.wasm
