// SPDX-License-Identifier: Apache-2.0
// Minimal zero-dependency ES-module wrapper for the FlashProve-Next WASM32 verifier (`fpn_wasm.wasm`, FPN2 Relation 2).
// Works unchanged in browsers (fetch) and Node.js >= 18 (file path / file: URL / bytes). See core/wasm/src/lib.rs for the ABI.
//
//   import { loadVerifier } from "./fpn_verify.mjs";
//   const v = await loadVerifier("./fpn_wasm.wasm");
//   const r = v.verifyRelation2({ proof, circuitDesc, circuitRoot, stmtDigest });   // all Uint8Array (roots: 32 bytes)
//   if (!r.ok) console.error(r.error);                                              // e.g. "E_SUMCHECK"
//
// `circuitRoot` / `stmtDigest` are MANDATORY pins (fail closed): omitting one yields E_CIRCUIT_UNPINNED / E_STMT_UNPINNED.

export const ABI_VERSION = 1;
/** Wrapper-local status (never returned by the module): the wasm instance trapped; treated as a rejection. */
export const E_TRAP = -100;

/** Code -> string table (index = code; 0 = VERIFIED). Mirrors `ERROR_STRINGS` in src/lib.rs; the module is authoritative. */
export const ERROR_STRINGS = Object.freeze([
  "VERIFIED", "E_LENGTH", "E_MAGIC", "E_VERSION", "E_FLAGS", "E_RESERVED", "E_PROFILE_ID", "E_PROFILE_PINNED",
  "E_REDUCED_SECURITY", "E_BACKEND_UNAVAILABLE", "E_PADDING", "E_NONCANONICAL", "E_SUMCHECK", "E_FINAL", "E_MERKLE",
  "E_GKR_ROOT", "E_GKR", "E_FOLD", "E_ZEROCHECK", "E_CIRCUIT_UNPINNED", "E_CIRCUIT_PINNED", "E_X_ROOT_UNPINNED",
  "E_X_ROOT_PINNED", "E_STMT_UNPINNED", "E_STMT_PINNED",
]);

const REQUIRED = ["memory", "fpn_abi_version", "fpn_alloc", "fpn_free", "fpn_verify_relation2_wasm", "fpn_error_ptr", "fpn_error_len"];

export function hexToBytes(hex) {
  if (typeof hex !== "string" || hex.length % 2 || /[^0-9a-fA-F]/.test(hex)) throw new TypeError("invalid hex string");
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(2 * i, 2 * i + 2), 16);
  return out;
}

export function bytesToHex(b) {
  return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}

function asBytes(v, name, len) {
  if (typeof v === "string") v = hexToBytes(v);
  if (v instanceof ArrayBuffer) v = new Uint8Array(v);
  if (!(v instanceof Uint8Array)) throw new TypeError(`${name} must be a Uint8Array${len ? " or hex string" : ""}`);
  if (len !== undefined && v.length !== len) throw new RangeError(`${name} must be exactly ${len} bytes`);
  if (v.length > 0xffffffff) throw new RangeError(`${name} is too large`);
  return v;
}

export class FpnVerifier {
  /** @param {WebAssembly.Exports} exports exports of an instantiated `fpn_wasm.wasm` */
  constructor(exports) {
    for (const k of REQUIRED) if (!(k in exports)) throw new Error(`fpn_wasm export missing: ${k}`);
    this.x = exports;
    const v = exports.fpn_abi_version() >>> 0;
    if (v !== ABI_VERSION) throw new Error(`fpn_wasm ABI version ${v} != expected ${ABI_VERSION}`);
  }

  /** String for a numeric status code, read from the module's own table (`E_TRAP` is wrapper-local). */
  errorString(code) {
    if (code === E_TRAP) return "E_TRAP";
    const x = this.x;
    const p = x.fpn_error_ptr(code) >>> 0, n = x.fpn_error_len(code) >>> 0;
    return new TextDecoder().decode(new Uint8Array(x.memory.buffer, p, n));
  }

  /**
   * Verify an FPN2 Relation 2 proof.
   * @returns {{ok: boolean, code: number, error: string}} `ok` only when the verifier returned VERIFIED (code 0).
   *          A wasm trap (never expected) is reported as `{ok:false, code:E_TRAP, error:"E_TRAP"}`, i.e. fail closed.
   */
  verifyRelation2({ proof, circuitDesc, publicInputs = null, circuitRoot, stmtDigest, allowReduced = false }) {
    proof = asBytes(proof, "proof");
    circuitDesc = asBytes(circuitDesc, "circuitDesc");
    const pubIn = publicInputs == null ? null : asBytes(publicInputs, "publicInputs");
    const root = circuitRoot == null ? null : asBytes(circuitRoot, "circuitRoot", 32);
    const stmt = stmtDigest == null ? null : asBytes(stmtDigest, "stmtDigest", 32);
    const x = this.x, held = [];
    const put = (b) => {                       // memory.buffer is re-read after every alloc (growth detaches it)
      if (b === null) return 0;
      const ptr = x.fpn_alloc(b.length) >>> 0;
      if (ptr === 0) throw new RangeError(`fpn_alloc(${b.length}) failed (out of wasm memory)`);
      held.push([ptr, b.length]);
      new Uint8Array(x.memory.buffer, ptr, b.length).set(b);
      return ptr;
    };
    let code;
    try {
      const pp = put(proof), dp = put(circuitDesc), rp = put(root), sp = put(stmt);
      if (pubIn !== null && pubIn.length > 0 && "fpn_verify_relation2_pub_wasm" in x) {
        const ip = put(pubIn);
        code = x.fpn_verify_relation2_pub_wasm(pp, proof.length, dp, circuitDesc.length, ip, pubIn.length, rp, sp, allowReduced ? 1 : 0) | 0;
      } else {
        code = x.fpn_verify_relation2_wasm(pp, proof.length, dp, circuitDesc.length, rp, sp, allowReduced ? 1 : 0) | 0;
      }
    } catch (e) {
      if (typeof WebAssembly !== "undefined" && e instanceof WebAssembly.RuntimeError) return { ok: false, code: E_TRAP, error: "E_TRAP" };
      throw e;
    } finally {
      for (const [p, n] of held) x.fpn_free(p, n);
    }
    return { ok: code === 0, code, error: this.errorString(code) };
  }
}

async function readSource(source) {
  if (source instanceof Uint8Array || source instanceof ArrayBuffer) return source;
  if (typeof Response !== "undefined" && source instanceof Response) return source;
  if (typeof source === "object" && source !== null && typeof source.then === "function") return readSource(await source);
  const isNode = typeof process !== "undefined" && !!process.versions?.node;
  const href = source instanceof URL ? source.href : String(source);
  if (isNode && !/^https?:/i.test(href)) {      // Node: fetch() has no file: support
    const { readFile } = await import("node:fs/promises");
    const { fileURLToPath } = await import("node:url");
    return readFile(/^file:/i.test(href) ? fileURLToPath(href) : href);
  }
  return fetch(source);
}

/**
 * Instantiate the verifier.
 * @param {string|URL|Response|Promise<Response>|Uint8Array|ArrayBuffer|WebAssembly.Module} source `.wasm` location or bytes
 */
export async function loadVerifier(source) {
  let instance;
  if (source instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(source, {});
  } else {
    const src = await readSource(source);
    if (typeof Response !== "undefined" && src instanceof Response) {
      if (!src.ok) throw new Error(`failed to fetch fpn_wasm.wasm: HTTP ${src.status}`);
      try {
        ({ instance } = await WebAssembly.instantiateStreaming(src.clone(), {}));
      } catch {                                   // wrong MIME type / non-streaming runtime
        ({ instance } = await WebAssembly.instantiate(await src.arrayBuffer(), {}));
      }
    } else {
      ({ instance } = await WebAssembly.instantiate(src, {}));
    }
  }
  return new FpnVerifier(instance.exports);
}
