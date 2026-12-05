#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the Lean Relation-2 verifier with the detached Python verifier.

Generates deterministic CPU-prover fixtures using the existing Relation-2 test circuit.
Requires NumPy and Lean 4.29.1. Run from any directory.
"""
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from check_rel3_vectors import LEAN_DIR, MODULES, REPO, compile_modules, find_lean

sys.path[:0] = [REPO, str(Path(REPO) / "tests/unit"), str(Path(REPO) / "verifier/python")]

import numpy as np

from fpn_verify_ref.relation2 import decode_circuit_desc, verify_relation2
from fpn_verify_ref.verify import Reject
import test_relation2_rust_e2e as fixtures


def main():
    lean = find_lean("lean")
    if lean is None:
        raise RuntimeError("Lean 4.29.1 is required")
    with tempfile.TemporaryDirectory() as tmp:
        env = compile_modules(lean, tmp, [*MODULES, "Fpn2Rel2"])
        if env is None:
            return 1
        proof_path = Path(tmp) / "proof.bin"
        desc_path = Path(tmp) / "desc.bin"
        cases = 0

        def compare(proof, desc, cli):
            nonlocal cases
            args = dict(zip(cli[::2], cli[1::2]))
            circuit = args.get("--circuit-root", "-")
            stmt = args.get("--stmt-digest", "-")
            try:
                expected = verify_relation2(
                    proof, desc,
                    expected_circuit_root=None if circuit == "-" else bytes.fromhex(circuit),
                    expected_stmt_digest=None if stmt == "-" else bytes.fromhex(stmt),
                )
            except Reject as error:
                expected = f"REJECTED: {error.code}"
            proof_path.write_bytes(proof)
            desc_path.write_bytes(desc)
            actual = subprocess.check_output(
                [lean, "--run", "tests/Rel2Vectors.lean", str(proof_path), str(desc_path), circuit, stmt],
                cwd=LEAN_DIR, env=env, text=True,
            ).strip()
            if actual != expected:
                raise AssertionError(f"Lean returned {actual!r}, Python returned {expected!r}")
            cases += 1
            return int(expected != "VERIFIED"), expected

        circuit = fixtures._build_r2_circuit()
        circuit.vec("large", 10, 1024, vals=np.arange(1024, dtype=np.int64), tail=0)
        v1 = fixtures.R2.prove_relation2(
            circuit, b"lean-v1-multi-size", queries=72, gkr_masks=4,
            rng=np.random.default_rng(42),
        )
        assert len(set(decode_circuit_desc(v1.desc)["group_ns"])) > 1
        pins = ["--circuit-root", v1.circuit_root.hex(), "--stmt-digest", v1.stmt_digest.hex()]
        assert compare(v1.container, v1.desc, pins) == (0, "VERIFIED")
        assert compare(v1.container, b"", pins[2:]) == (1, "REJECTED: E_CIRCUIT_UNPINNED")
        assert compare(v1.container[:-1] + b"\1", v1.desc, pins) == (1, "REJECTED: E_PADDING")
        edited = bytearray(v1.container)
        edited[64 + v1.body_used - 1] ^= 1
        assert compare(edited, v1.desc, pins) == (1, "REJECTED: E_MERKLE")

        test = fixtures.TestRelation2RustE2E("test_multiphase_v2_challenge_ast_and_q128_floor")
        with patch.object(fixtures, "_run_both", compare):
            test.test_multiphase_v2_challenge_ast_and_q128_floor()
        # ZK descriptor admissibility: v2 rejects all-Boolean-fixed views with E_NONCANONICAL!
        circuit = fixtures.Z.Circuit(True)
        x = circuit.vec("x", 1, 1, vals=[5], tail=1)
        y = circuit.vec("y", 1, 1, vals=[5], tail=1)
        view_x = fixtures.Z.Ex.atom(fixtures.Z.View(x, varmap=[("const", 0)]))
        view_y = fixtures.Z.Ex.atom(fixtures.Z.View(y, varmap=[("const", 0)]))
        circuit.sumzero(1, view_x - view_y)
        proof = fixtures.R2.prove_relation2_multiphase(
            circuit, [(1, 0, None)], {}, b"same-public-statement",
            queries=128, rng=np.random.default_rng(17),
        )
        pins = ["--circuit-root", proof.circuit_root.hex(), "--stmt-digest", proof.stmt_digest.hex()]
        assert compare(proof.container, proof.desc, pins) == (1, "REJECTED: E_NONCANONICAL")

        # Public inputs + PublicHorner (tags 10 & 11) positive & tampered parity check across Lean + Python!
        pub_path = Path(tmp) / "pub.bin"
        seq = [101, 202, 303]
        pub_scalar = 777
        c_pub = fixtures.Z.Circuit(True)
        # 64-row space: col a[i] = seq[i] for i < 3 else 0; col acc[i+1] = acc[i] * ch + a[i] (for i < 3)
        a_vals = np.zeros(64, dtype=np.int64)
        a_vals[:3] = seq
        v_a = c_pub.vec("a", 6, 64, vals=a_vals, tail=0)
        v_s = c_pub.vec("s", 6, 64, vals=np.full(64, pub_scalar, dtype=np.int64), tail=0)
        ch0 = fixtures.R2.ChallengeAtom(0, 0)
        pub0 = fixtures.R2.PublicAtom(0, pub_scalar)
        ph0 = fixtures.R2.PublicHornerAtom(0, 0, 0)
        v_acc = c_pub.vec("acc", 6, 64, phase=10, tail=0)
        v_acc.is_ext = True
        ex_a = fixtures.Z.Ex.atom(fixtures.Z.View(v_a))
        ex_s = fixtures.Z.Ex.atom(fixtures.Z.View(v_s))
        ex_acc = fixtures.Z.Ex.atom(fixtures.Z.View(v_acc))
        ex_acc_nxt = fixtures.Z.Ex.atom(fixtures.Z.View(v_acc, shift=1))
        ind0 = fixtures.Z.Ex.atom(fixtures.Z.SelLt(list(range(6)), 1))
        sel3 = fixtures.Z.Ex.atom(fixtures.Z.SelLt(list(range(6)), 3))
        ind3 = fixtures.Z.Ex.atom(fixtures.Z.SelLt(list(range(6)), 4)) - sel3
        c_pub.zero(6, ex_s - fixtures.Z.Ex.atom(pub0))
        c_pub.zero(6, ind0 * ex_acc)
        c_pub.zero(6, sel3 * (ex_acc_nxt - (ex_acc * fixtures.Z.Ex.atom(ch0) + ex_a)))
        c_pub.zero(6, ind3 * (ex_acc - fixtures.Z.Ex.atom(ph0)))
        def _fill_p10(_cir, chs):
            r = chs[0][0]
            acc_e = np.zeros((3, 64), dtype=np.uint64)
            cur = fixtures.R2.ZERO
            for i in range(3):
                cur = fixtures.R2.hadd(fixtures.R2.hmul(cur, r), fixtures.R2.hf(seq[i]))
                acc_e[:, i + 1] = cur
            v_acc.vals = acc_e
        art_p = fixtures.R2.prove_relation2_multiphase(
            c_pub, [(1, 1, None), (10, 0, _fill_p10)], {(0, 0): ch0}, b"pub-horner-stmt",
            public_vals=[pub_scalar], public_seqs=[seq], public_horner_atoms=[ph0],
            queries=128, rng=np.random.default_rng(23),
        )
        for label, pub_b, want in [
            ("honest_pub_horner", art_p.public_inputs, "VERIFIED"),
            ("tampered_pub_seq", fixtures.R2.encode_public_inputs([pub_scalar], [[101, 202, 999]]), "REJECTED: E_SUMCHECK"),
            ("tampered_pub_val", fixtures.R2.encode_public_inputs([778], [seq]), "REJECTED: E_SUMCHECK"),
            ("missing_pub_inputs", b"", "REJECTED: E_LENGTH"),
        ]:
            try:
                exp = verify_relation2(
                    art_p.container, art_p.desc, raw_pub=pub_b,
                    expected_circuit_root=art_p.circuit_root,
                    expected_stmt_digest=art_p.stmt_digest,
                )
            except Reject as err:
                exp = f"REJECTED: {err.code}"
            assert exp == want, f"{label}: got {exp}, want {want}"
            proof_path.write_bytes(art_p.container)
            desc_path.write_bytes(art_p.desc)
            pub_path.write_bytes(pub_b)
            act = subprocess.check_output(
                [lean, "--run", "tests/Rel2Vectors.lean", str(proof_path), str(desc_path),
                 art_p.circuit_root.hex(), art_p.stmt_digest.hex(), str(pub_path) if pub_b else "-"],
                cwd=LEAN_DIR, env=env, text=True,
            ).strip()
            if act != exp:
                raise AssertionError(f"{label}: Lean={act!r} != Python={exp!r}")
            cases += 1

        print(f"OK: Lean and detached Python agree on {cases} Relation-2 cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
