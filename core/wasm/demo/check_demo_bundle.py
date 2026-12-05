#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Three-verifier cross-check of the browser demo bundle in `docs/wasm/demo/` (CPU only, standard library only).

For the honest proof, each 1-byte tamper in `manifest.json` and the pin-misuse cases, the native Rust `fpn-verify`,
the detached Python reference verifier (`verifier/python/fpn_verify_ref`) and the WASM32 module served from
`docs/wasm/` (run in Node via `core/wasm/test_demo_bundle.mjs`) must return the same verdict and reject code.

  cargo build --manifest-path core/Cargo.toml --release --bin fpn-verify
  python3 core/wasm/demo/check_demo_bundle.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEMO = ROOT / "docs" / "wasm" / "demo"
RUST_BIN = ROOT / "core" / "target" / "release" / "fpn-verify"


def run_rust(proof: Path, args: list[str]) -> tuple[str, float]:
    t0 = time.perf_counter()
    p = subprocess.run([str(RUST_BIN), str(proof), *args], capture_output=True, text=True)
    return p.stdout.strip() or p.stderr.strip(), (time.perf_counter() - t0) * 1e3


def run_python(proof: Path, args: list[str]) -> tuple[str, float]:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "verifier" / "python"), CUDA_VISIBLE_DEVICES="")
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "fpn_verify_ref", str(proof), *args], capture_output=True, text=True,
                       env=env, cwd=str(ROOT / "verifier" / "python"))
    return p.stdout.strip() or p.stderr.strip(), (time.perf_counter() - t0) * 1e3


def main() -> int:
    if not RUST_BIN.is_file():
        print(f"missing {RUST_BIN.relative_to(ROOT)}; build it with:\n"
              "  cargo build --manifest-path core/Cargo.toml --release --bin fpn-verify", file=sys.stderr)
        return 2
    m = json.loads((DEMO / "manifest.json").read_text(encoding="utf-8"))
    proof = gzip.decompress((DEMO / "proof.fpn2.gz").read_bytes())
    assert hashlib.sha256(proof).hexdigest() == m["sha256"]["proof.fpn2"], "proof.fpn2 sha256 mismatch"
    desc, pub = DEMO / "desc.bin", DEMO / "pub.bin"
    base = ["--circuit-desc", str(desc), "--public-inputs", str(pub)]
    pins = ["--circuit-root", m["circuit_root"], "--stmt-digest", m["stmt_digest"]]

    with tempfile.TemporaryDirectory() as td:
        cases: list[tuple[str, Path, list[str], str]] = []
        honest = Path(td) / "proof.fpn2"
        honest.write_bytes(proof)
        cases.append(("honest", honest, ["--profile", "fpn2-llm-std-v1", *base, *pins], "VERIFIED"))
        for t in m["tamper"]:
            bad = bytearray(proof)
            bad[t["offset"]] ^= t["xor"]
            f = Path(td) / f"tamper_{t['id']}.fpn2"
            f.write_bytes(bytes(bad))
            cases.append((f"tamper:{t['id']}", f, [*base, *pins], f"REJECTED: {t['expect']}"))
        cases += [
            ("no circuit_root pin", honest, [*base, "--stmt-digest", m["stmt_digest"]], "REJECTED: E_CIRCUIT_UNPINNED"),
            ("no stmt_digest pin", honest, [*base, "--circuit-root", m["circuit_root"]], "REJECTED: E_STMT_UNPINNED"),
            ("wrong circuit_root", honest, [*base, "--circuit-root", "00" * 32, "--stmt-digest", m["stmt_digest"]],
             "REJECTED: E_CIRCUIT_PINNED"),
            ("wrong stmt_digest", honest, [*base, "--circuit-root", m["circuit_root"], "--stmt-digest", "00" * 32],
             "REJECTED: E_STMT_PINNED"),
        ]
        run_rust(honest, cases[0][2])          # warm-up: first launch of a fresh binary pays OS start-up checks
        rows = []
        for name, f, args, expect in cases:
            rs, t_rs = run_rust(f, args)
            py, t_py = run_python(f, args)
            assert rs == expect, f"{name}: Rust {rs!r} != {expect!r}"
            assert py == expect, f"{name}: Python {py!r} != {expect!r}"
            rows.append((name, expect, t_rs, t_py))

    node = subprocess.run(["node", str(ROOT / "core" / "wasm" / "test_demo_bundle.mjs"), "--json"],
                          capture_output=True, text=True)
    assert node.returncode == 0, f"WASM check failed:\n{node.stdout}\n{node.stderr}"
    wasm = {r["case"]: r for r in json.loads(node.stdout)["results"]}
    for name, expect, _, _ in rows:
        got = wasm[name]["got"]
        assert ("VERIFIED" if got == "VERIFIED" else f"REJECTED: {got}") == expect, f"{name}: WASM {got!r} != {expect!r}"

    print(f"circuit_root {m['circuit_root']}\nstmt_digest  {m['stmt_digest']}")
    print(f"{'case':22s} {'verdict (Rust = Python = WASM)':32s} {'Rust':>8s} {'Python':>9s} {'WASM':>8s}")
    for name, expect, t_rs, t_py in rows:
        tw = wasm[name].get("median_ms")
        tws = f"{tw:6.1f}ms" if tw is not None else "       -"
        print(f"{name:22s} {expect:32s} {t_rs:6.1f}ms {t_py:7.1f}ms {tws}")
    print("Rust and Python times are process wall clock (incl. start-up); WASM is the in-process median.")
    print("demo bundle: all three verifiers agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
