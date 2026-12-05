# SPDX-License-Identifier: Apache-2.0
"""Structural `compile_air` cache isolation (relation-4 lowering).

    PYTHONPATH=prover:serve:verifier/python python3 -W error -m unittest tests/unit/test_lower_compile_air_cache.py
"""
import unittest

from fpn_prover.backend.fpn2 import FOLDED_AIR_N12, FOLDED_AIR_V1
from fpn_prover.circuit import e2e_prover as E2E
from fpn_prover.circuit import lower as LW
from fpn_prover.ir.gadget_ir import ConstraintSpec, LookupSpec, Program


# ============================================================================== compile_air cache
def tiny(coeff=1, const=0, a_name="a", a_bits=8, order=0, lookup_cols=("a",), producer="t", hint_offset=0):
    """A small program on FOLDED_AIR_N12: c = coeff * a * b + const, d = a + b (+ one reference predicate)."""
    p = Program()
    a = p.wire(a_name, a_bits, "x", producer)
    b = p.wire("b", 8, "x", "t")
    c = p.wire("c", 21, "y", "t")
    d = p.aux("d", 14, "y", "t", lambda w: w[a_name] + w["b"] + hint_offset)
    gates = [("mul", c - a * b * coeff - const), ("sum", d - a - b)]
    for name, diff in (gates if order == 0 else gates[::-1]):
        p.equal(name, diff)
    p.lookups.append(LookupSpec("lk", tuple(x if x != "a" else a_name for x in lookup_cols), lambda *v: True))
    return p


class CompileAirCacheTests(unittest.TestCase):
    def setUp(self):
        LW.clear_air_cache()

    def fp(self, program, profile=FOLDED_AIR_N12):
        return LW.air_program_fingerprint(program, profile)

    def test_hit_returns_identical_immutable_circuit_with_callers_hints(self):
        p1, p2 = tiny(), tiny()
        self.assertIsNot(p1, p2)
        c1 = LW.compile_air(p1, FOLDED_AIR_N12)
        hits = LW.AIR_CACHE_STATS["hits"]
        c2 = LW.compile_air(p2, FOLDED_AIR_N12)
        self.assertEqual(LW.AIR_CACHE_STATS["hits"], hits + 1)
        self.assertIs(c2.table, c1.table)
        self.assertEqual((c2.root, c2.digest, c2.rows, c2.variables), (c1.root, c1.digest, c1.rows, c1.variables))
        self.assertIs(c2.hints["d"], p2.hints["d"])          # prover-side hints come from the CALLER's program
        self.assertIs(c1.hints["d"], p1.hints["d"])
        ref = LW._compile_air_uncached(tiny(), FOLDED_AIR_N12)
        self.assertEqual((ref.root, ref.digest, ref.table, ref.rows, ref.defs, ref.manifest),
                         (c2.root, c2.digest, c2.table, c2.rows, c2.defs, c2.manifest))
        # a different hint (prover-side only) is NOT part of the public circuit: same entry, caller's hint used
        p3 = tiny(hint_offset=1)
        c3 = LW.compile_air(p3, FOLDED_AIR_N12)
        self.assertEqual(c3.root, c1.root)
        self.assertIs(c3.hints["d"], p3.hints["d"])
        w = {"a": 3, "b": 5, "c": 15}
        self.assertEqual(LW.assign_air(c2, p2, w).values["d"], 8)
        with self.assertRaises(LW.LoweringError):           # p3's hint gives d = 9: the `sum` gate rejects it
            LW.assign_air(c3, p3, w)

    def test_returned_dicts_cannot_contaminate_the_cache(self):
        c1 = LW.compile_air(tiny(), FOLDED_AIR_N12)
        c1.manifest.clear()
        c1.defs["bogus"] = ("lin", ())
        c2 = LW.compile_air(tiny(), FOLDED_AIR_N12)
        self.assertIn("mul", c2.manifest)
        self.assertNotIn("bogus", c2.defs)

    def test_linear_accumulator_defs_are_immutable_tuples(self):
        """Security audit MINOR regression: linear accumulator terms in `defs` must be tuples, not shared lists."""
        p = Program()
        ws = [p.wire(f"x{i}", 8, "x", "t") for i in range(4)]
        out = p.wire("out", 12, "y", "t")
        p.equal("sum4", out - ws[0] - ws[1] - ws[2] - ws[3])
        c1 = LW.compile_air(p, FOLDED_AIR_N12)
        lin_entries = [d for d in c1.defs.values() if d[0] == "lin"]
        self.assertTrue(lin_entries)
        for _, terms in lin_entries:
            self.assertIsInstance(terms, tuple)
        c2 = LW.compile_air(p, FOLDED_AIR_N12)
        w = {"x0": 1, "x1": 2, "x2": 3, "x3": 4, "out": 10}
        self.assertEqual(LW.assign_air(c1, p, w).values, LW.assign_air(c2, p, w).values)

    def test_widened_column_spec_invalidates_bounds_memo_and_never_contaminates_cache(self):
        """Security audit MAJOR regression: widening an existing column spec must re-run check_bounds()."""
        from dataclasses import replace as dc_replace

        p = tiny(a_bits=8)
        LW.compile_air(p, FOLDED_AIR_N12)                        # populates p._bounds_checked
        # Replace column spec 'a' in-place with a wider bound so `a * b` exceeds 2^62.
        p.columns["a"] = dc_replace(p.columns["a"], signed_bound_bits=56)
        with self.assertRaisesRegex(ValueError, "signed lift bound"):
            LW.compile_air(p, FOLDED_AIR_N12)
        # A fresh widened program with the same structure must also be rejected (no poisoned cache entry).
        fresh_wide = tiny(a_bits=56)
        with self.assertRaisesRegex(ValueError, "signed lift bound"):
            LW.compile_air(fresh_wide, FOLDED_AIR_N12)

    def test_expr_args_are_immutable_tuples_and_profile_is_isolated(self):
        """Security audit regressions: Expr coerces list args to tuples and AirCircuit.profile is copied."""
        from fpn_prover.ir.gadget_ir import Expr

        p = Program()
        wa = p.wire("a", 8, "x", "t")
        wb = p.wire("b", 8, "x", "t")
        raw_args = [wa, wb]
        expr = Expr("+", raw_args)
        self.assertIsInstance(expr.args, tuple)
        raw_args[1] = Expr("const", [1 << 63])                   # mutating caller's list cannot alter Expr
        self.assertEqual(expr.args, (wa, wb))
        p.equal("sum", expr - wa - wb)
        c1 = LW.compile_air(p, FOLDED_AIR_N12)
        orig_n = FOLDED_AIR_N12["n_vars"]
        c1.profile["n_vars"] = 999
        self.assertEqual(FOLDED_AIR_N12["n_vars"], orig_n)       # caller mutation cannot alter global default
        c2 = LW.compile_air(p, FOLDED_AIR_N12)
        self.assertEqual(c2.profile["n_vars"], orig_n)           # nor subsequent cached returns

        class EvilStr(str):
            pass

        with self.assertRaises(TypeError):
            Expr(EvilStr("+"), (wa, wb))
        with self.assertRaises(TypeError):
            p.wire("evil_meta", 8, EvilStr("x"), "t")
        with self.assertRaises(TypeError):
            p.wire("evil_prod", 8, "x", EvilStr("t"))

    def test_every_structural_mutation_gets_a_distinct_key_and_circuit(self):
        base = tiny()
        c0 = LW.compile_air(base, FOLDED_AIR_N12)
        k0 = self.fp(base)
        # Mutations that change the lowered Plonkish table: distinct key AND distinct circuit_root.
        for label, prog in (("coefficient (same shape, D12)", tiny(coeff=2)),
                            ("constant (same shape)", tiny(const=1)),
                            ("wire bits", tiny(a_bits=15)),
                            ("constraint order", tiny(order=1))):
            with self.subTest(label):
                self.assertNotEqual(self.fp(prog), k0)
                c = LW.compile_air(prog, FOLDED_AIR_N12)
                self.assertNotEqual(c.root, c0.root)
                self.assertNotEqual(c.digest, c0.digest)
                self.assertIsNot(c.table, c0.table)
                ref = LW._compile_air_uncached(prog, FOLDED_AIR_N12)
                self.assertEqual((c.root, c.digest), (ref.root, ref.digest))
        # Renames / public metadata outside the index-wired table (wire names, reference-predicate columns,
        # producer): distinct key AND distinct circuit digest (the digest feeds the relation-4 binding nonce).
        for label, prog in (("wire rename", tiny(a_name="a2")), ("lookup columns", tiny(lookup_cols=("b",))),
                            ("producer", tiny(producer="u"))):
            with self.subTest(label):
                self.assertNotEqual(self.fp(prog), k0)
                c = LW.compile_air(prog, FOLDED_AIR_N12)
                self.assertNotEqual(c.digest, c0.digest)
                self.assertEqual(c.digest, LW._compile_air_uncached(prog, FOLDED_AIR_N12).digest)
        # Profile: distinct key and distinct root (different K).
        self.assertNotEqual(self.fp(base, FOLDED_AIR_V1), k0)
        self.assertNotEqual(LW.compile_air(tiny(), FOLDED_AIR_V1).root, c0.root)

    def test_in_place_mutation_of_a_compiled_program_never_hits_stale_entry(self):
        p = tiny()
        c0 = LW.compile_air(p, FOLDED_AIR_N12)
        k0 = self.fp(p)
        a, b, c = (p.columns[n] for n in "abc")
        from fpn_prover.ir.gadget_ir import Expr
        wa, wb, wc = (Expr("wire", (n,)) for n in "abc")
        p.constraints[0] = ConstraintSpec("mul", wc - wa * wb * 3)
        self.assertNotEqual(self.fp(p), k0)
        c1 = LW.compile_air(p, FOLDED_AIR_N12)
        self.assertNotEqual(c1.root, c0.root)
        self.assertEqual(c1.root, LW._compile_air_uncached(p, FOLDED_AIR_N12).root)
        p.columns["b"] = type(b)("b", 1, "x", "t", 9)        # widen one wire in place
        c2 = LW.compile_air(p, FOLDED_AIR_N12)
        self.assertNotIn(c2.root, (c0.root, c1.root))
        self.assertEqual(c2.root, LW._compile_air_uncached(p, FOLDED_AIR_N12).root)

    def test_encoding_is_self_delimiting(self):
        # wire names that would collide under naive concatenation stay distinct
        p1, p2 = Program(), Program()
        x1, y1 = p1.wire("ab", 8, "x", "t"), p1.wire("c", 8, "x", "t")
        x2, y2 = p2.wire("a", 8, "x", "t"), p2.wire("bc", 8, "x", "t")
        p1.equal("g", x1 - y1)
        p2.equal("g", x2 - y2)
        self.assertNotEqual(self.fp(p1), self.fp(p2))
        self.assertNotEqual(LW._expr_code(x1 - y1), LW._expr_code(x2 - y2))

    def test_real_block_program_caches_and_matches_uncached(self):
        prog, _ = E2E.build_program()
        c1 = LW.compile_air(prog)
        c2 = LW.compile_air(E2E.build_program()[0])
        self.assertIs(c2.table, c1.table)
        self.assertEqual(c1.root, LW._compile_air_uncached(E2E.build_program()[0], FOLDED_AIR_V1).root)


if __name__ == "__main__":
    unittest.main()
