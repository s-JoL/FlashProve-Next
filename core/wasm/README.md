# fpn-wasm — standalone WASM32 browser verifier (FPN2 Relation 2)

Zero third-party crates: `fpn-wasm` depends only on the in-tree `fpn-core` (which stays `#![forbid(unsafe_code)]` and is
untouched). The only `unsafe` is the pointer plumbing of the C ABI in `src/lib.rs` (`mod abi`).

```sh
rustup target add wasm32-unknown-unknown
cargo build --manifest-path core/wasm/Cargo.toml --release --target wasm32-unknown-unknown
# -> core/wasm/target/wasm32-unknown-unknown/release/fpn_wasm.wasm  (~289 KB, ~84 KB gzip, no imports)
cargo clippy --manifest-path core/wasm/Cargo.toml -- -D warnings
cargo test   --manifest-path core/wasm/Cargo.toml                  # host-side ABI tests
node core/wasm/test_fpn_verify.mjs [path/to/fpn_wasm.wasm]         # JS wrapper test (Node >= 18)
```

```js
import { loadVerifier } from "./fpn_verify.mjs";            // browser: fetch(); Node: file path / bytes
const v = await loadVerifier("./fpn_wasm.wasm");
const r = v.verifyRelation2({ proof, circuitDesc, circuitRoot, stmtDigest }); // Uint8Array | hex string
// r = { ok: true, code: 0, error: "VERIFIED" }  or  { ok: false, code: 12, error: "E_SUMCHECK" }
```

`circuitRoot` and `stmtDigest` are mandatory pins; omitting one fails closed (`E_CIRCUIT_UNPINNED` / `E_STMT_UNPINNED`).
Caller responsibility: for external-seed (`ExtSeed-153`) proofs, the calling application must independently record the
pre-challenge commitment `C_pre` before obtaining an unpredictable external seed `c_ext`, derive `stmtDigest` locally
from trusted application inputs (request/response tokens, `model_id`, `C_pre`, `c_ext`), and pass that derived
`stmtDigest` to `verifyRelation2`.
ABI: `fpn_abi_version`, `fpn_alloc`, `fpn_free`, `fpn_verify_relation2_wasm`, `fpn_error_ptr`, `fpn_error_len`
(codes: `0` VERIFIED, `1..=24` = `RejectCode` in declaration order, `-1` null pointer, `-2` oversized buffer).

## Browser demo (`docs/`)

`docs/index.html` loads `docs/wasm/fpn_wasm.wasm` through `docs/wasm/fpn_verify.mjs` (a byte-identical copy of the
wrapper here) and verifies the bundle in `docs/wasm/demo/`: one real `FPN2` Relation 2 v2 proof (`fpn2-llm-std-v1`,
`Q = 128`, 8,388,608-byte container shipped gzip-compressed) of a small demonstration circuit, its `desc.bin`,
`pub.bin` and `manifest.json` (pins, SHA-256 sums, and three 1-byte tampers with their expected codes).
`docs/wasm/blake2b.mjs` recomputes `circuit_root` and `stmt_digest` in the page instead of trusting the manifest.

```sh
bash core/wasm/build_docs_wasm.sh [--regen]     # rebuild + copy the wasm; --regen re-proves the bundle (NumPy)
node core/wasm/test_demo_bundle.mjs             # WASM: honest VERIFIED, E_GKR / E_SUMCHECK / E_PADDING, pin misuse
python3 core/wasm/demo/check_demo_bundle.py     # Rust = Python reference = WASM on every case
```

Serve `docs/` over HTTP (`python3 -m http.server -d docs 8000`); browsers block `fetch()` on `file://` pages.
