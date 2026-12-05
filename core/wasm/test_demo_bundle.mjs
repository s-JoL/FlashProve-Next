// SPDX-License-Identifier: Apache-2.0
// End-to-end check of the published browser verifier (Node >= 18, no dependencies):
//   node core/wasm/test_demo_bundle.mjs [--json] [--runs N]
// Loads docs/wasm/fpn_wasm.wasm through docs/wasm/fpn_verify.mjs (the exact files the page serves), inflates
// docs/wasm/demo/proof.fpn2.gz, and asserts: the honest proof is VERIFIED; each 1-byte tamper listed in
// manifest.json is REJECTED with its exact code; pin misuse fails closed. Prints wall-clock verify times.
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import zlib from "node:zlib";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const WEB = path.join(ROOT, "docs", "wasm");
const DEMO = path.join(WEB, "demo");
const args = process.argv.slice(2);
const asJson = args.includes("--json");
const runs = Number(args[args.indexOf("--runs") + 1]) || 20;
const sha256 = (b) => crypto.createHash("sha256").update(b).digest("hex");

// The page imports docs/wasm/fpn_verify.mjs; it must be the reviewed wrapper from core/wasm, byte for byte.
assert.equal(
  sha256(fs.readFileSync(path.join(WEB, "fpn_verify.mjs"))),
  sha256(fs.readFileSync(path.join(ROOT, "core", "wasm", "fpn_verify.mjs"))),
  "docs/wasm/fpn_verify.mjs differs from core/wasm/fpn_verify.mjs",
);
const { loadVerifier, bytesToHex } = await import(pathToFileURL(path.join(WEB, "fpn_verify.mjs")).href);
const { circuitRootOf, stmtDigestOf } = await import(pathToFileURL(path.join(WEB, "blake2b.mjs")).href);

const wasmBytes = fs.readFileSync(path.join(WEB, "fpn_wasm.wasm"));
const mod = new WebAssembly.Module(wasmBytes);
assert.deepEqual(WebAssembly.Module.imports(mod), [], "fpn_wasm.wasm must have no imports");
const v = await loadVerifier(mod);

const m = JSON.parse(fs.readFileSync(path.join(DEMO, "manifest.json"), "utf8"));
const gz = fs.readFileSync(path.join(DEMO, "proof.fpn2.gz"));
const desc = fs.readFileSync(path.join(DEMO, "desc.bin"));
const pub = fs.readFileSync(path.join(DEMO, "pub.bin"));
const proof = new Uint8Array(zlib.gunzipSync(gz));
for (const [name, blob] of [["proof.fpn2.gz", gz], ["desc.bin", desc], ["pub.bin", pub], ["proof.fpn2", proof]]) {
  assert.equal(sha256(blob), m.sha256[name], `sha256 mismatch: ${name}`);
}
assert.equal(proof.length, m.container_bytes);
assert.equal(proof.length, 8 * 1024 * 1024);
// CircuitDesc v2 header: magic "FPN2DESC", u16 version, u8 n_max, u16 queries (little-endian).
assert.equal(Buffer.from(desc.subarray(0, 8)).toString("latin1"), "FPN2DESC");
assert.equal(desc.readUInt16LE(8), 2, "CircuitDesc version");
const queries = desc.readUInt16LE(11);
assert.ok(queries >= 128, `Q = ${queries} < 128`);

// The page recomputes both pins locally (docs/wasm/blake2b.mjs) instead of trusting the served manifest.
const stmtOf = (pubBytes) => {
  const dom = new TextEncoder().encode(m.stmt_domain);
  const st = new Uint8Array(dom.length + 1 + pubBytes.length);
  st.set(dom); st.set(pubBytes, dom.length + 1);           // domain, 0x00, FPN2PUB\0 public inputs
  return bytesToHex(stmtDigestOf(st));
};
assert.equal(bytesToHex(circuitRootOf(desc)), m.circuit_root, "circuit_root != BLAKE2b(desc.bin)");
assert.equal(stmtOf(pub), m.stmt_digest, "stmt_digest != BLAKE2b(statement)");

const pins = { circuitRoot: m.circuit_root, stmtDigest: m.stmt_digest };
const verify = (p, extra = {}) => v.verifyRelation2({ proof: p, circuitDesc: desc, publicInputs: pub, ...pins, ...extra });
const timed = (p) => {
  const ts = [];
  let r;
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    r = verify(p);
    ts.push(performance.now() - t0);
  }
  ts.sort((a, b) => a - b);
  return { r, median_ms: ts[ts.length >> 1] };
};

const t0 = performance.now();
const first = verify(proof);
const firstMs = performance.now() - t0;
const results = [];
const honest = timed(proof);
assert.deepEqual(first, { ok: true, code: 0, error: "VERIFIED" });
assert.deepEqual(honest.r, { ok: true, code: 0, error: "VERIFIED" });
results.push({ case: "honest", got: honest.r.error, expect: "VERIFIED", first_ms: firstMs, median_ms: honest.median_ms });

assert.ok(m.tamper.length === 3);
for (const t of m.tamper) {
  const bad = proof.slice();
  bad[t.offset] ^= t.xor;
  const { r, median_ms } = timed(bad);
  assert.equal(r.ok, false, `${t.id} accepted`);
  assert.equal(r.error, t.expect, `${t.id}: got ${r.error}, expected ${t.expect}`);
  results.push({ case: `tamper:${t.id}`, offset: t.offset, got: r.error, expect: t.expect, median_ms });
}

// Fail-closed pin handling and public-input binding.
const pinCases = [
  ["no circuit_root pin", { circuitRoot: null }, "E_CIRCUIT_UNPINNED"],
  ["no stmt_digest pin", { stmtDigest: null }, "E_STMT_UNPINNED"],
  ["wrong circuit_root", { circuitRoot: "00".repeat(32) }, "E_CIRCUIT_PINNED"],
  ["wrong stmt_digest", { stmtDigest: "00".repeat(32) }, "E_STMT_PINNED"],
];
for (const [name, extra, expect] of pinCases) {
  const r = verify(proof, extra);
  assert.equal(r.error, expect, `${name}: got ${r.error}`);
  results.push({ case: name, got: r.error, expect });
}
// The client's copy of one reply token differs from the proven one (last u64 of pub.bin is the last token).
const pubBad = Uint8Array.from(pub);
pubBad[pubBad.length - 8] ^= 1;
let r = verify(proof, { publicInputs: pubBad, stmtDigest: stmtOf(pubBad) });   // client derives its own pin
assert.equal(r.error, "E_STMT_PINNED", `token edit, own stmt pin: got ${r.error}`);
results.push({ case: "client token differs", got: r.error, expect: "E_STMT_PINNED" });
r = verify(proof, { publicInputs: pubBad });                                    // stale pin, edited inputs
assert.equal(r.ok, false, "edited public inputs accepted under the original stmt pin");
results.push({ case: "public inputs edited", got: r.error, expect: "REJECTED" });

const summary = {
  wasm_bytes: wasmBytes.length,
  wasm_sha256: sha256(wasmBytes),
  proof_gz_bytes: gz.length,
  container_bytes: proof.length,
  queries,
  runs,
  node: process.version,
  results,
};
if (asJson) {
  console.log(JSON.stringify(summary));
} else {
  console.log(`fpn_wasm.wasm ${wasmBytes.length} B, proof.fpn2.gz ${gz.length} B -> ${proof.length} B, Q = ${queries}`);
  for (const x of results) {
    const t = x.median_ms === undefined ? "" : `  median ${x.median_ms.toFixed(1)} ms${x.first_ms ? `, first ${x.first_ms.toFixed(1)} ms` : ""}`;
    console.log(`  ${x.case.padEnd(22)} ${x.got.padEnd(20)}${t}`);
  }
  console.log("docs/wasm demo bundle: all checks passed");
}
