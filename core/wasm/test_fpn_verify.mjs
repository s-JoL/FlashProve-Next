// SPDX-License-Identifier: Apache-2.0
// Node >= 18 smoke test of the JS wrapper's ABI marshaling against a JS-implemented stand-in for the wasm exports
// (no wasm toolchain needed):  node core/wasm/test_fpn_verify.mjs
// With a built module:         node core/wasm/test_fpn_verify.mjs path/to/fpn_wasm.wasm   (also checks real rejections)
import assert from "node:assert/strict";
import { FpnVerifier, ERROR_STRINGS, loadVerifier, bytesToHex, hexToBytes } from "./fpn_verify.mjs";

const memory = new WebAssembly.Memory({ initial: 1, maximum: 64 });
let bump = 1024; const live = new Map(); let seen = null;
const enc = new TextEncoder();
const strings = [...ERROR_STRINGS, "E_ABI_NULL"].map((s) => enc.encode(s));
new Uint8Array(memory.buffer).fill(0);
const tbl = strings.map((s) => { const p = bump; new Uint8Array(memory.buffer).set(s, p); bump += s.length; return p; });
const fake = {
  memory, fpn_abi_version: () => 1,
  fpn_alloc(n) {
    const p = (bump += 8); bump += Math.max(n, 1);
    if (bump > memory.buffer.byteLength - 64) memory.grow(8);          // detaches old buffers, like real growth
    live.set(p, n); return p;
  },
  fpn_free(p, n) { assert.equal(live.get(p), n); live.delete(p); },
  fpn_verify_relation2_wasm(pp, pl, dp, dl, rp, sp, ar) {
    const m = new Uint8Array(memory.buffer);
    seen = { proof: m.slice(pp, pp + pl), desc: m.slice(dp, dp + dl), root: rp ? m.slice(rp, rp + 32) : null,
             stmt: sp ? m.slice(sp, sp + 32) : null, ar };
    if (!rp) return 19; if (!sp) return 23;
    return seen.proof[0] === 0xAA ? 0 : 12;
  },
  fpn_error_ptr: (c) => tbl[c < 0 ? 25 : c], fpn_error_len: (c) => strings[c < 0 ? 25 : c].length,
};
const v = new FpnVerifier(fake);
const proof = new Uint8Array(5000).fill(0xAA), desc = Uint8Array.of(1, 2, 3);
const root = new Uint8Array(32).fill(7), stmt = hexToBytes("ab".repeat(32));
let r = v.verifyRelation2({ proof, circuitDesc: desc, circuitRoot: root, stmtDigest: stmt, allowReduced: true });
assert.deepEqual(r, { ok: true, code: 0, error: "VERIFIED" });
assert.deepEqual([...seen.proof], [...proof]); assert.deepEqual([...seen.desc], [1, 2, 3]);
assert.equal(bytesToHex(seen.stmt), "ab".repeat(32)); assert.equal(seen.ar, 1); assert.equal(live.size, 0);
r = v.verifyRelation2({ proof: Uint8Array.of(1), circuitDesc: desc, circuitRoot: bytesToHex(root), stmtDigest: stmt });
assert.deepEqual(r, { ok: false, code: 12, error: "E_SUMCHECK" });
r = v.verifyRelation2({ proof, circuitDesc: desc, stmtDigest: stmt });
assert.deepEqual(r, { ok: false, code: 19, error: "E_CIRCUIT_UNPINNED" }); assert.equal(live.size, 0);
assert.throws(() => v.verifyRelation2({ proof, circuitDesc: desc, circuitRoot: new Uint8Array(31), stmtDigest: stmt }), RangeError);
assert.throws(() => new FpnVerifier({ memory }), /export missing/);
assert.equal(v.errorString(-1), "E_ABI_NULL");

if (process.argv[2]) {                                                    // real module: fail-closed behaviour on junk input
  const real = await loadVerifier(process.argv[2]);
  const junk = real.verifyRelation2({ proof: new Uint8Array(16), circuitDesc: new Uint8Array(4) });
  assert.equal(junk.ok, false); console.log("real module rejects junk:", junk.error);
}
console.log("fpn_verify.mjs ABI marshaling OK");
