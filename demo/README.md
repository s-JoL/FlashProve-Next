# CPU demos (`demo/`)

Both demos run on a CPU with no GPU and no model weights.

```bash
pip install numpy
cargo build --release --manifest-path core/Cargo.toml --bin fpn-verify
python3 demo/verify_real_llm_bundle.py   # ends with "ALL REAL QWEN3-4B BUNDLE CHECKS PASSED!"
python3 demo/run_v1_relation2_demo.py    # ends with "ALL v1.0 RELATION-2 CHECKS PASSED!"
```

## A real `Qwen3-4B` proof

`real_llm_bundle/` holds an honest 8 MiB `FPN2` proof of one `Qwen3-4B` request (4.02 B `bf16`
scalars, profile `P256`), produced by the Python prover on the released unified circuit
(`circuit_root = 9baa4dc2…`). Next to it are the 7,985,467-byte circuit descriptor, the public
inputs, and the statement; `manifest.json` records their sizes, the two pins, and the SHA-256 of
every file.

`verify_real_llm_bundle.py` decompresses the bundle, recomputes `circuit_root` and `stmt_digest`
from the raw bytes, and verifies the proof with the Rust `fpn-verify`, the detached Python verifier,
and the shipped WebAssembly module (run in Node.js 18 or later when it is installed). It then checks
that a one-byte proof tamper and a wrong `stmt_digest` pin are rejected by each verifier. On an
Apple M1 laptop, each verification takes about 0.2–0.4 s in Rust and WebAssembly and about 2 s in
Python.

## The reference circuit

`run_v1_relation2_demo.py` proves a small 64-row reference circuit as a relation-2
(`LLM_INFERENCE_V2`) `FPN2` container (fixed 8 MiB, `Q = 128`) and checks it with both the Rust
`fpn-verify` and the detached Python verifier.

It checks one honest proof and rejects: a missing or wrong `--circuit-root` pin, a missing or different
`--stmt-digest` pin, nonzero padding, truncation, a witness-only gate forgery (`E_SUMCHECK`) and a
witness-only out-of-table lookup forgery (`E_GKR_ROOT`). Two proofs of the same statement share no
non-zero 64-byte block.

Cheating matrices and the other model proofs come from the GPU benchmarks in
[`benchmarks/prover/`](../benchmarks/prover); their results are recorded as JSON receipts.
