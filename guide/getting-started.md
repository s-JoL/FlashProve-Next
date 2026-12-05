# Getting started

Run every command from the repository root.

## Route 1: verify a real proof in your browser (10 seconds)

No install, no GPU, no weights. Serve the static `docs/` folder and open it in any modern browser:

```bash
python3 -m http.server -d docs 8000
# open http://localhost:8000
```

The page loads our zero-dependency WebAssembly build of `fpn-verify` (`289 KB` uncompressed,
`~84 KB` gzipped) and a real `8 MiB` `FPN2 Relation 2 v2` (`Q = 128`) proof. It recomputes
`circuit_root` and `stmt_digest` in JavaScript, times verification locally in your browser (running
the same bundle via `node core/wasm/test_demo_bundle.mjs` measures ~10 ms steady-state / ~33 ms
first call), and lets you flip a reply token or a single proof byte to watch it reject immediately.
You can also drop your own `.fpn2`, `desc.bin`, and `pub.bin` files into the tab; nothing leaves
the browser.

## Route 2: check a real `Qwen3-4B` proof from the command line (about one minute)

Requires a recent stable Rust toolchain, Python 3.10+, and NumPy. No GPU or model weights needed.
Node.js 18 or later is optional and adds the WebAssembly check.

```bash
pip install numpy
cargo build --release --manifest-path core/Cargo.toml --bin fpn-verify
python3 demo/verify_real_llm_bundle.py
```

[`demo/real_llm_bundle/`](../demo/real_llm_bundle) holds an honest 8 MiB `FPN2` proof of one
`Qwen3-4B` request (4.02 B `bf16` scalars, profile `P256`), produced by the Python prover on the
released unified circuit (`circuit_root = 9baa4dc2…`), with its 7,985,467-byte circuit descriptor,
public inputs, and statement, gzip-compressed to 4.5 MiB in total. `manifest.json` records the
SHA-256 of every file. The script decompresses the bundle, recomputes `circuit_root` and
`stmt_digest` from the raw bytes, and verifies the proof with three verifiers: the Rust binary
`fpn-verify`, the detached pure-Python reference, and the shipped WebAssembly module (run in
Node.js when it is installed). It then checks that a one-byte proof tamper and a wrong
`stmt_digest` pin are rejected by each, and exits with `ALL REAL QWEN3-4B BUNDLE CHECKS PASSED!`.
On an Apple M1 laptop, each verification takes about 0.2–0.4 s in Rust and WebAssembly and about
2 s in Python.

To exercise the verifiers' error handling on a small reference circuit:

```bash
python3 demo/run_v1_relation2_demo.py
```

This compiles a 64-row reference circuit, writes an 8 MiB `FPN2` proof, and checks it with two
independent implementations: the Rust binary `fpn-verify` and the detached pure-Python reference.
It then verifies that both reject the same bad inputs with the same error code (wrong or missing
pins, changed padding, truncated files, broken gates, and range violations) and exits with
`ALL v1.0 RELATION-2 CHECKS PASSED!`.

**Scope of the offline demos.** The browser bundle and `run_v1_relation2_demo.py` exercise the
real wire format, descriptor decoder, pin checks, and verifiers on a small reference circuit.
`verify_real_llm_bundle.py` checks a full-model proof, but only one honest proof of one request;
the cheating matrices and the other model proofs come from GPU runs and are recorded in the JSON
receipts under [`benchmarks/`](../benchmarks) rather than shipped as proof files.

## Route 3: run the verifier and WASM test suites

```bash
cargo clippy --manifest-path core/Cargo.toml --all-targets -- -D warnings
cargo test --release --manifest-path core/Cargo.toml
cargo test --manifest-path core/wasm/Cargo.toml
PYTHONPATH=verifier/python python3 -W error -m unittest discover -s verifier/python/tests
```

The Rust suite includes exhaustive byte-flip tamper tests and takes a couple of minutes. The
detached Python verifier tests take under a minute and have AST checks verifying zero imports from
`prover/`.

To rebuild the WebAssembly bundle and run the Node cross-check against Rust and Python:

```bash
rustup target add wasm32-unknown-unknown
bash core/wasm/build_docs_wasm.sh
node core/wasm/test_demo_bundle.mjs
```

## Route 4: check the Lean 4 proofs

Requires [`elan`](https://github.com/leanprover/elan). Downloading the Mathlib cache is large.

```bash
cd lean
lake exe cache get
bash check.sh
```

`check.sh` verifies all 37 modules and 998 axiom-audited declarations, failing on any `sorry`,
`native_decide`, or non-standard axiom. To read the English statements beside their Lean source
without installing Lean, open [`lean/STATEMENTS.html`](../lean/STATEMENTS.html) in a browser.

## Route 5: serve and prove real models on a GPU

Requires Linux, an NVIDIA GPU, PyTorch, CuPy, vLLM 0.33, and local checkpoints (`Qwen3-4B`,
`gpt-oss-20b`, or `Qwen3-30B-A3B-FP8`). See [Serving](serving.md). Measured runs used an 84 GB
RTX 6000D ([Performance](performance.md)).

Benchmark drivers and their checked-in JSON receipts live in [`benchmarks/prover/`](../benchmarks/prover):

- `bench_c1_full_model_rtx6000d.py` — dense cheating matrix: full-checkpoint commitment, honest
  proofs, and 14-case cheating matrix. Its checked-in receipt came from the pre-unification dense
  circuit; today the driver proves on the released unified circuit.
- `bench_c2_live_vllm_closed_loop_rtx6000d.py` — live vLLM HTTP benchmark: HTTP server (full CUDA
  graphs), prover daemon, 12 honest proofs across 10 positive API scenario groups, and schema
  forgery rejection.
- `bench_c3_unified_multifamily_rtx6000d.py` — unified three-model benchmark: three checkpoints
  across two model families (`Qwen3-4B`, `gpt-oss-20b`, `Qwen3-30B-A3B-FP8`) under one unified
  `circuit_root`, with MoE and FP8 cheats.
- `bench_c4_batch_ni_longctx_rtx6000d.py` — memory / NI / 4k benchmark: one-shot `NI` slice
  release, `HASH_GRADE_40`, `Qwen3-0.6B` 4k context, and host process-tree PSS.

[REVIEW.md](../REVIEW.md#4-receipt-provenance) maps each receipt to its circuit and snapshot.

## Rebuild figures, statements page, and PDF

```bash
pip install matplotlib
python3 paper/figures/gen_all_figures.py        # six PDF + SVG figures and measurements.tex
python3 lean/scripts/build_statements_html.py   # lean/STATEMENTS.html
tectonic paper/main.tex                         # paper/main.pdf
```
