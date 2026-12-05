# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for `folded_engine` (unified Folded ZK Engine with 0 Phase-2 LogUp + batched coset-4 PCS)
and `FPN2 Relation 2` external-seed `C_pre` binding and 8 MiB container framing."""
from __future__ import annotations

import copy
import unittest
import numpy as np

from prover.fpn_prover.backend import folded_engine as FE
from prover.fpn_prover.backend import multi_gkr as MG
from prover.fpn_prover.backend import multi_pcs as MP
from prover.fpn_prover.backend import relation2 as R2
from prover.fpn_prover.circuit import dsl as G
from prover.fpn_prover.circuit import dsl as Z
from prover.fpn_prover.circuit import protocol as PROT


class TestFoldedEngineCore(unittest.TestCase):
    def _build_synth_circuit(self, prove=True, cheat_range=False, cheat_gate=False, cheat_deg2_sel=False):
        """Synthetic circuit exercising zerocheck, sumzero, 1-col range lookup, 2-col table lookup,
        a degree-2 lookup selector, and an interactive commit round."""
        ctx = G.Ctx(prove)
        sp = ctx.space("m64", [("x", 6)], padded=False)   # 64 rows, content = 32
        N = sp.content
        a_v = np.arange(N, dtype=np.int64) % 8
        b_v = (np.arange(N, dtype=np.int64) * 3 + 1) % 8
        c_v = a_v * b_v
        if cheat_gate:
            c_v[5] += 1
        if cheat_range:
            a_v[3] = 50  # outside [0, 32)

        ca = sp.col("a", a_v if prove else None)
        cb = sp.col("b", b_v if prove else None)
        cc = sp.col("c", c_v if prove else None)
        sp.zero(ca.ex * cb.ex - cc.ex, tag="mul")

        # 1-col lookup table [0, 32)
        G.table(ctx, "rng32", [np.arange(32, dtype=np.int64)])
        G.wire_lookup(ctx, "rng32", sp, [ca.ex], [a_v] if prove else None)
        G.wire_lookup(ctx, "rng32", sp, [cb.ex], [b_v] if prove else None)

        # 2-col lookup table (x, x^2) for x in [0, 32) with a degree-2 boolean selector s1 * s2
        tx = np.arange(32, dtype=np.int64)
        G.table(ctx, "sq32", [tx, tx * tx])

        s1_v = (np.arange(N, dtype=np.int64) % 2 == 0).astype(np.int64)
        s2_v = (np.arange(N, dtype=np.int64) < 20).astype(np.int64)
        cs1 = sp.col("s1", s1_v if prove else None)
        cs2 = sp.col("s2", s2_v if prove else None)
        sq_v = a_v * a_v
        if cheat_deg2_sel:
            sq_v[2] = 999  # row 2 has s1=1, s2=1 -> active bad lookup!
        csq = sp.col("sq", sq_v if prove else None)
        # Active only when s1 * s2 == 1 (degree-2 selector!)
        G.wire_lookup(
            ctx, "sq32", sp, [ca.ex, csq.ex], [a_v, sq_v] if prove else None,
            sel=cs1.ex * cs2.ex, sel_vals=(s1_v * s2_v) if prove else None,
        )

        # Interactive commit round: draw challenge gamma, commit d = a + gamma * b, check zero
        def rnd(tr):
            gam = tr.ext()
            dv = None
            if prove:
                from prover.fpn_prover.backend.field import hadd, hf, hmul
                arr = np.zeros((3, 1 << sp.nv), dtype=np.uint64)
                for i in range(N):
                    val = hadd(hf(int(a_v[i])), hmul(gam, hf(int(b_v[i]))))
                    arr[0, i], arr[1, i], arr[2, i] = val
                dv = arr
            v_d = ctx.cir.vec("rnd.d", sp.nv, N, phase=ctx.cir.cur_phase)
            v_d.is_ext = True
            if prove:
                v_d.vals = dv
            sp.zero(Z.Ex.atom(Z.View(v_d)) - ca.ex - cb.ex * Z.Ex.const(gam), tag="rnd_lin")

        ctx.cir.rounds.append(rnd)
        return ctx.cir

    def test_synth_honest_zero_phase2_and_verify(self):
        for gkr_max_s in (26, 8):
            cir_p = self._build_synth_circuit(prove=True)
            stmt = {"test": f"synth_v1_{gkr_max_s}"}
            rng = np.random.default_rng(101)
            pf, info = FE.prove_folded(cir_p, stmt, queries=4, gkr_masks=4, gkr_max_s=gkr_max_s, rng=rng)
            self.assertEqual(info["phase2_cells"], 0)
            self.assertGreater(len(info["gkr_s"]), 0)
            if gkr_max_s == 8:
                self.assertGreaterEqual(len(info["gkr_s"]), 2)

            cir_v = self._build_synth_circuit(prove=False)
            self.assertTrue(FE.verify_folded(cir_v, stmt, pf, min_queries=4))
            # Default production min_queries=128 MUST reject weak queries=4 proof
            with self.assertRaises(FE.FoldedEngineError) as cm_q:
                FE.verify_folded(self._build_synth_circuit(prove=False), stmt, pf)
            self.assertEqual(cm_q.exception.code, "E_REDUCED_SECURITY")

    def test_synth_rejects_cheating_witnesses(self):
        stmt = {"test": "synth_cheat"}
        # 1. Gate violation (c != a*b)
        cir_p = self._build_synth_circuit(prove=True, cheat_gate=True)
        pf, _ = FE.prove_folded(cir_p, stmt, queries=4, gkr_masks=4, rng=np.random.default_rng(1))
        with self.assertRaises((FE.FoldedEngineError, MP.MultiPcsError, MG.MultiGkrError)):
            FE.verify_folded(self._build_synth_circuit(prove=False), stmt, pf, min_queries=4)

        # 2. Out-of-table range lookup (a[3] = 50 not in [0, 32))
        old_force = Z.FORCE
        Z.FORCE = True
        try:
            cir_p = self._build_synth_circuit(prove=True, cheat_range=True)
            pf, _ = FE.prove_folded(cir_p, stmt, queries=4, gkr_masks=4, rng=np.random.default_rng(2))
        finally:
            Z.FORCE = old_force
        with self.assertRaises(MG.MultiGkrError) as cm:
            FE.verify_folded(self._build_synth_circuit(prove=False), stmt, pf, min_queries=4)
        self.assertEqual(cm.exception.code, "E_GKR_ROOT")

        # 3. Degree-2 selector lookup cheat (sq[2] = 999 while s1*s2 == 1)
        Z.FORCE = True
        try:
            cir_p = self._build_synth_circuit(prove=True, cheat_deg2_sel=True)
            pf, _ = FE.prove_folded(cir_p, stmt, queries=4, gkr_masks=4, rng=np.random.default_rng(3))
        finally:
            Z.FORCE = old_force
        with self.assertRaises(MG.MultiGkrError) as cm:
            FE.verify_folded(self._build_synth_circuit(prove=False), stmt, pf, min_queries=4)
        self.assertEqual(cm.exception.code, "E_GKR_ROOT")

    def test_streaming_lazy_groups_bit_exact_parity(self):
        """Lazy host-free group/weight streaming (`stream_min_n=8`) is bit-identical to eager (`stream_min_n=30`),
        including padded Vec tails."""
        def _make(prove: bool):
            ctx = G.Ctx(prove)
            sp = ctx.space("pad_s", [("x", 6)], padded=True)
            n = sp.content
            a = (np.arange(n, dtype=np.int64) * 3 + 1) % 32 if prove else None
            b = (np.arange(n, dtype=np.int64) * 5 + 2) % 32 if prove else None
            c = a * b if prove else None
            ca, cb, cc = sp.col("a", a), sp.col("b", b), sp.col("c", c)
            sp.zero(ca.ex * cb.ex - cc.ex, tag="mul")
            return ctx.cir

        stmt = {"test": "stream_parity"}
        pf_eager, _ = FE.prove_folded(_make(True), stmt, queries=8, gkr_masks=4, rng=np.random.default_rng(77), stream_min_n=30)
        pf_stream, _ = FE.prove_folded(_make(True), stmt, queries=8, gkr_masks=4, rng=np.random.default_rng(77), stream_min_n=8)
        self.assertEqual(pf_eager, pf_stream)
        FE.verify_folded(_make(False), stmt, pf_stream, min_queries=8)


class TestFoldedEngineExternalSeedAndFpn2Framing(unittest.TestCase):
    def test_protocol_v2_external_seed_c_pre_binding_and_rejection(self):
        """Protocol v2 external-seed mode (`protocol.py`): `PreCommitLedger` locks `C_pre` and `c_ext`,
        rejecting any retry attempt that swaps `C_pre` or grinds a second `c_ext`."""
        ledger = PROT.PreCommitLedger()
        x0 = b"request-and-visible-reply"
        root = b"\x22" * 32
        c_pre = b"\x33" * 32
        s1 = ledger.seed(x0, root, c_pre, b"\xaa" * 32)
        self.assertEqual(s1, ledger.seed(x0, root, c_pre, b"\xaa" * 32))
        with self.assertRaises(PROT.RetryError):
            ledger.seed(x0, root, b"\x99" * 32, b"\xaa" * 32)
        with self.assertRaises(PROT.RetryError):
            ledger.seed(x0, root, c_pre, b"\xbb" * 32)

    def test_fpn2_relation2_fixed_size_8mib_framing_and_tamper_rejection(self):
        """`FPN2 Relation 2` v2 enforces exact 8 MiB zero-padded framing, Q >= 128 unique-decoding floor,
        mandatory circuit_root and stmt_digest pinning, and rejects any padding or length tampering."""
        ctx = G.Ctx(True)
        sp = ctx.space("fr", [("x", 5)], padded=False)
        n = sp.content
        a = np.arange(n, dtype=np.int64) % 8
        b = (np.arange(n, dtype=np.int64) + 3) % 8
        ca, cb, cc = sp.col("a", a), sp.col("b", b), sp.col("c", a * b)
        sp.zero(ca.ex * cb.ex - cc.ex, tag="mul")
        art = R2.prove_relation2(ctx.cir, b"fpn2-framing-stmt", queries=128, gkr_masks=4)
        self.assertEqual(len(art.container), 8 * 1024 * 1024)

        from verifier.python.fpn_verify_ref import relation2 as VR2
        from verifier.python.fpn_verify_ref.wire import Reject

        self.assertEqual(
            VR2.verify_relation2(
                art.container, art.desc,
                expected_circuit_root=art.circuit_root,
                expected_stmt_digest=art.stmt_digest,
                raw_pub=art.public_inputs,
            ),
            "VERIFIED",
        )
        # Non-zero byte in tail padding -> E_PADDING
        tampered = bytearray(art.container)
        tampered[-1] ^= 1
        with self.assertRaises(Reject) as cm_pad:
            VR2.verify_relation2(
                bytes(tampered), art.desc,
                expected_circuit_root=art.circuit_root,
                expected_stmt_digest=art.stmt_digest,
                raw_pub=art.public_inputs,
            )
        self.assertEqual(cm_pad.exception.code, "E_PADDING")

        # Truncated container -> E_LENGTH
        with self.assertRaises(Reject) as cm_len:
            VR2.verify_relation2(
                art.container[:-1], art.desc,
                expected_circuit_root=art.circuit_root,
                expected_stmt_digest=art.stmt_digest,
                raw_pub=art.public_inputs,
            )
        self.assertEqual(cm_len.exception.code, "E_LENGTH")

        # Missing circuit_root pin -> E_CIRCUIT_UNPINNED
        with self.assertRaises(Reject) as cm_cu:
            VR2.verify_relation2(
                art.container, art.desc,
                expected_stmt_digest=art.stmt_digest,
                raw_pub=art.public_inputs,
            )
        self.assertEqual(cm_cu.exception.code, "E_CIRCUIT_UNPINNED")

        # Missing stmt_digest pin -> E_STMT_UNPINNED
        with self.assertRaises(Reject) as cm_su:
            VR2.verify_relation2(
                art.container, art.desc,
                expected_circuit_root=art.circuit_root,
                raw_pub=art.public_inputs,
            )
        self.assertEqual(cm_su.exception.code, "E_STMT_UNPINNED")


if __name__ == "__main__":
    unittest.main()
