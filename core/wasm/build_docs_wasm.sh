#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rebuild the static browser verifier served from docs/ (CPU only):
#   docs/wasm/fpn_wasm.wasm   wasm32-unknown-unknown release build of core/wasm (no imports)
#   docs/wasm/fpn_verify.mjs  copy of core/wasm/fpn_verify.mjs
#   docs/wasm/demo/*          demo proof bundle (regenerated only with --regen; needs a Python with NumPy)
# then cross-checks the bundle with the Rust, Python and WASM verifiers.
#   bash core/wasm/build_docs_wasm.sh [--regen]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python3}"

REPO_ROOT="$(pwd)"
WASM_RUSTFLAGS="--remap-path-prefix=${REPO_ROOT}=/fpn --remap-path-prefix=${HOME}=/home/user -C strip=debuginfo"
RUSTFLAGS="${WASM_RUSTFLAGS}" cargo build --manifest-path core/wasm/Cargo.toml --release --target wasm32-unknown-unknown
cargo build --manifest-path core/Cargo.toml --release --bin fpn-verify
mkdir -p docs/wasm
cp core/wasm/target/wasm32-unknown-unknown/release/fpn_wasm.wasm docs/wasm/fpn_wasm.wasm
cp core/wasm/fpn_verify.mjs docs/wasm/fpn_verify.mjs
if [[ "${1:-}" == "--regen" ]]; then
  CUDA_VISIBLE_DEVICES="" "$PY" core/wasm/demo/gen_demo_bundle.py
fi
node core/wasm/test_demo_bundle.mjs
"$PY" core/wasm/demo/check_demo_bundle.py
