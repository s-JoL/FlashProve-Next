#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the bundled real Qwen3-4B (4.02B bf16) 8 MiB FPN2 proof on CPU (no GPU, no weights).

Decompresses `demo/real_llm_bundle/desc.bin.gz` (7,985,467 B, unified circuit_root 9baa4dc2...)
and `Qwen3-4B.proof.fpn2.gz` (8,388,608 B), recomputes `circuit_root` and `stmt_digest` from the
raw bytes, verifies the honest proof across:
  1. Zero-dependency Rust CLI (`core/target/release/fpn-verify`),
  2. Detached pure-Python reference verifier (`verifier/python/fpn_verify_ref`),
  3. Shipped WebAssembly verifier (`docs/wasm/fpn_wasm.wasm`, when Node >= 18 is available),
and checks that a 1-byte proof tamper and a mismatched `stmt_digest` pin are both rejected.

Usage:
    CUDA_VISIBLE_DEVICES="" python3 demo/verify_real_llm_bundle.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "demo" / "real_llm_bundle"
RUST_BIN = ROOT / "core" / "target" / "release" / "fpn-verify"
WASM_DIR = ROOT / "docs" / "wasm"

sys.path.insert(0, str(ROOT / "verifier" / "python"))
from fpn_verify_ref import relation2 as VR2  # noqa: E402
from fpn_verify_ref.wire import Reject  # noqa: E402


def _py_verify(proof_b: bytes, desc_b: bytes, root_b: bytes, sdig_b: bytes, pub_b: bytes) -> tuple[bool, str]:
    try:
        res = VR2.verify_relation2(
            proof_b, desc_b, raw_pub=pub_b, expected_circuit_root=root_b, expected_stmt_digest=sdig_b,
        )
        return (res == "VERIFIED"), res
    except Reject as e:
        return False, f"REJECTED: {e}"


def _b256(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=32).digest()


def _check_rust(desc_p: Path, root_hex: str, stmt_p: Path, pub_p: Path, proof_p: Path,
                *, stmt_digest_override: str | None = None) -> tuple[bool, str, float]:
    cmd = [
        str(RUST_BIN),
        "--circuit-desc", str(desc_p),
        "--circuit-root", root_hex,
        "--public-inputs", str(pub_p),
    ]
    if stmt_digest_override is not None:
        cmd += ["--stmt-digest", stmt_digest_override]
    else:
        cmd += ["--stmt-file", str(stmt_p)]
    cmd.append(str(proof_p))
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    ms = (time.perf_counter() - t0) * 1000.0
    out = (r.stdout.strip() or r.stderr.strip())
    return (r.returncode == 0 and out.startswith("VERIFIED")), out, ms


def _check_wasm(desc_p: Path, root_hex: str, stmt_digest_hex: str, pub_p: Path,
                proof_p: Path, tamper_p: Path) -> tuple[float, str]:
    script = f"""
import fs from "node:fs";
import path from "node:path";
import {{ pathToFileURL }} from "node:url";
const {{ loadVerifier, bytesToHex }} = await import(pathToFileURL({json.dumps(str(WASM_DIR / 'fpn_verify.mjs'))}).href);
const {{ circuitRootOf, stmtDigestOf }} = await import(pathToFileURL({json.dumps(str(WASM_DIR / 'blake2b.mjs'))}).href);
const mod = new WebAssembly.Module(fs.readFileSync({json.dumps(str(WASM_DIR / 'fpn_wasm.wasm'))}));
const v = await loadVerifier(mod);
const desc = new Uint8Array(fs.readFileSync({json.dumps(str(desc_p))}));
const pub = new Uint8Array(fs.readFileSync({json.dumps(str(pub_p))}));
const proof = new Uint8Array(fs.readFileSync({json.dumps(str(proof_p))}));
const tamper = new Uint8Array(fs.readFileSync({json.dumps(str(tamper_p))}));
const root = bytesToHex(circuitRootOf(desc));
if (root !== {json.dumps(root_hex)}) throw new Error("WASM root mismatch");
const t0 = performance.now();
const okRes = v.verifyRelation2({{ proof, circuitDesc: desc, publicInputs: pub, circuitRoot: root, stmtDigest: {json.dumps(stmt_digest_hex)} }});
const ms = performance.now() - t0;
const badRes = v.verifyRelation2({{ proof: tamper, circuitDesc: desc, publicInputs: pub, circuitRoot: root, stmtDigest: {json.dumps(stmt_digest_hex)} }});
const pinRes = v.verifyRelation2({{ proof, circuitDesc: desc, publicInputs: pub, circuitRoot: root, stmtDigest: "00".repeat(32) }});
if (!okRes.ok || badRes.ok || pinRes.ok) throw new Error(JSON.stringify({{ okRes, badRes, pinRes }}));
console.log(JSON.stringify({{ ms, tamper_code: badRes.code, pin_code: pinRes.code }}));
"""
    r = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"WASM verification failed: {r.stderr.strip() or r.stdout.strip()}")
    info = json.loads(r.stdout.strip())
    return float(info["ms"]), f"tamper_code={info['tamper_code']}, pin_code={info['pin_code']}"


def main() -> int:
    manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    desc_gz = (BUNDLE / "desc.bin.gz").read_bytes()
    proof_gz = (BUNDLE / "Qwen3-4B.proof.fpn2.gz").read_bytes()
    pub_b = (BUNDLE / "Qwen3-4B.pub.bin").read_bytes()
    stmt_b = (BUNDLE / "Qwen3-4B.stmt.bin").read_bytes()

    desc_b = gzip.decompress(desc_gz)
    proof_b = gzip.decompress(proof_gz)

    for name, blob in (
        ("desc.bin.gz", desc_gz),
        ("desc.bin", desc_b),
        ("Qwen3-4B.proof.fpn2.gz", proof_gz),
        ("Qwen3-4B.proof.fpn2", proof_b),
        ("Qwen3-4B.pub.bin", pub_b),
        ("Qwen3-4B.stmt.bin", stmt_b),
    ):
        got = hashlib.sha256(blob).hexdigest()
        want = manifest["sha256"][name]
        if got != want:
            raise SystemExit(f"FAIL: sha256 mismatch for {name}: got {got}, expected {want}")

    root_b = VR2.circuit_desc_root(desc_b)
    sdig_b = VR2.stmt_digest_bytes(stmt_b)
    if root_b.hex() != manifest["circuit_root"]:
        raise SystemExit(f"FAIL: circuit_root mismatch: {root_b.hex()}")
    if sdig_b.hex() != manifest["stmt_digest"]:
        raise SystemExit(f"FAIL: stmt_digest mismatch: {sdig_b.hex()}")

    print(
        f"Bundle: {manifest['model']} ({manifest['precision']}, profile={manifest['profile']}, "
        f"prover={manifest['prover_engine']})\n"
        f"  circuit_root: {root_b.hex()}\n"
        f"  stmt_digest:  {sdig_b.hex()}\n"
        f"  sizes:        proof={len(proof_b):,} B, desc={len(desc_b):,} B, pub={len(pub_b):,} B"
    )

    # 1. Detached pure-Python reference verifier (honest + 1-byte tamper + bad pin)
    tampered = bytearray(proof_b)
    tampered[256] ^= 0x01
    tampered_b = bytes(tampered)

    t0 = time.perf_counter()
    py_ok, py_msg = _py_verify(proof_b, desc_b, root_b, sdig_b, pub_b)
    py_ms = (time.perf_counter() - t0) * 1000.0
    if not py_ok:
        raise SystemExit(f"FAIL: Python verifier rejected honest proof: {py_msg}")
    py_bad_ok, py_bad_msg = _py_verify(tampered_b, desc_b, root_b, sdig_b, pub_b)
    py_pin_ok, py_pin_msg = _py_verify(proof_b, desc_b, root_b, bytes(32), pub_b)
    if py_bad_ok or py_pin_ok:
        raise SystemExit(f"FAIL: Python verifier accepted tamper/bad-pin: {py_bad_msg} / {py_pin_msg}")
    print(f"  Python verifier: VERIFIED in {py_ms:.1f} ms (tamper -> {py_bad_msg}; bad pin -> {py_pin_msg})")

    with tempfile.TemporaryDirectory(prefix="fpn_real_llm_") as td:
        td_p = Path(td)
        desc_p = td_p / "desc.bin"
        proof_p = td_p / "proof.fpn2"
        tamper_p = td_p / "tampered.fpn2"
        pub_p = td_p / "pub.bin"
        stmt_p = td_p / "stmt.bin"
        desc_p.write_bytes(desc_b)
        proof_p.write_bytes(proof_b)
        tamper_p.write_bytes(tampered_b)
        pub_p.write_bytes(pub_b)
        stmt_p.write_bytes(stmt_b)

        # 2. Zero-dependency Rust CLI (if built)
        if RUST_BIN.is_file():
            rs_ok, rs_msg, rs_ms = _check_rust(desc_p, root_b.hex(), stmt_p, pub_p, proof_p)
            rs_bad_ok, rs_bad_msg, _ = _check_rust(desc_p, root_b.hex(), stmt_p, pub_p, tamper_p)
            rs_pin_ok, rs_pin_msg, _ = _check_rust(
                desc_p, root_b.hex(), stmt_p, pub_p, proof_p, stmt_digest_override="00" * 32,
            )
            if not rs_ok or rs_bad_ok or rs_pin_ok:
                raise SystemExit(f"FAIL: Rust verifier mismatch: {rs_msg} / {rs_bad_msg} / {rs_pin_msg}")
            print(f"  Rust fpn-verify: VERIFIED in {rs_ms:.1f} ms (tamper -> {rs_bad_msg}; bad pin -> {rs_pin_msg})")
        else:
            print(f"  Rust fpn-verify: skipped (build with `cargo build --release --manifest-path core/Cargo.toml --bin fpn-verify`)")

        # 3. Shipped browser WebAssembly module via Node >= 18 (if installed)
        if shutil.which("node") and (WASM_DIR / "fpn_wasm.wasm").is_file():
            wasm_ms, wasm_neg = _check_wasm(desc_p, root_b.hex(), sdig_b.hex(), pub_p, proof_p, tamper_p)
            print(f"  WASM verifier:   VERIFIED in {wasm_ms:.1f} ms ({wasm_neg})")
        else:
            print("  WASM verifier:   skipped (Node.js not found)")

    print("ALL REAL QWEN3-4B BUNDLE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
