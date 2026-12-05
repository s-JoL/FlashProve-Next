# SPDX-License-Identifier: Apache-2.0
"""Prover decoupling: ``prover/fpn_prover`` must not import the retired v1 ``flashprove_next`` package (AST check; the
package itself is deleted), and the prover Goldilocks field (``prover/fpn_prover/backend/field.py``) must agree
element-wise with the independent verifier reference field (``verifier/python/fpn_verify_ref/field.py``).

    python3 -W error -m unittest tests.unit.test_prover_decoupling
"""
import ast
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
os.environ.setdefault("FPN_NO_NATIVE", "1")
for p in (ROOT, os.path.join(ROOT, "verifier", "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

PROVER = os.path.join(ROOT, "prover", "fpn_prover")
EXCLUDED: set[str] = set()
FORBIDDEN = "flashprove_next"
DYNAMIC_IMPORTERS = {"import_module", "__import__", "find_spec", "find_loader", "import_from_path"}


def _call_name(func):
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def prover_modules():
    for dirpath, _dirs, files in os.walk(PROVER):
        for f in sorted(files):
            if f.endswith(".py"):
                path = os.path.join(dirpath, f)
                if os.path.relpath(path, PROVER) not in EXCLUDED and f"{os.sep}tests{os.sep}" not in path:
                    yield path


def forbidden_imports(path):
    """(lineno, statement) of every import of ``flashprove_next`` (any depth, incl. function-local)."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [(node.lineno, a.name) for a in node.names if a.name.split(".")[0] == FORBIDDEN]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == FORBIDDEN:
            bad.append((node.lineno, node.module))
        elif isinstance(node, ast.Call) and _call_name(node.func) in DYNAMIC_IMPORTERS:
            # importlib.import_module("flashprove_next.x"), __import__("flashprove_next"), find_spec(...) with a
            # constant (or an f-string / concatenation containing a constant) naming the package
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                        and sub.value.split(".")[0].strip() == FORBIDDEN:
                    bad.append((node.lineno, f"{_call_name(node.func)}({sub.value!r})"))
    return bad


class ProverDecouplingAst(unittest.TestCase):
    def test_modules_found(self):
        mods = {os.path.relpath(p, PROVER) for p in prover_modules()}
        self.assertIn(os.path.join("backend", "field.py"), mods)
        self.assertIn(os.path.join("backend", "folded_air.py"), mods)
        self.assertIn(os.path.join("ir", "gadget_ir.py"), mods)
        self.assertIn(os.path.join("circuit", "lower.py"), mods)
        self.assertTrue(EXCLUDED.isdisjoint(mods))

    def test_no_flashprove_next_imports(self):
        offenders = {os.path.relpath(p, ROOT): b for p in prover_modules() if (b := forbidden_imports(p))}
        self.assertEqual(offenders, {}, f"prover modules must not import {FORBIDDEN}")

    def test_checker_detects_violations(self):
        import tempfile
        for src in ("from flashprove_next.field import P\n", "import flashprove_next.field as f\n",
                    "def g():\n    from flashprove_next import field\n",
                    "import importlib\nimportlib.import_module('flashprove_next.build_ext')\n",
                    "import importlib.util\nimportlib.util.find_spec('flashprove_next')\n",
                    "__import__('flashprove_next.field')\n"):
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
                fh.write(src)
            try:
                self.assertTrue(forbidden_imports(fh.name), src)
            finally:
                os.unlink(fh.name)


class ProverFieldMatchesReference(unittest.TestCase):
    """Host scalars and the NumPy ``CPU`` array back end vs the detached exact-int verifier reference."""

    def setUp(self):
        from fpn_verify_ref import field as ref
        from prover.fpn_prover.backend import field as pf
        self.ref, self.pf = ref, pf
        self.rng = random.Random(7)

    def rnd_e(self):
        return tuple(self.rng.randrange(self.pf.P) for _ in range(3))

    def edge_e(self):
        """Random elements mixed with limb edge cases (0, 1, p-1, 2^32 boundaries)."""
        edges = (0, 1, self.pf.P - 1, (1 << 32) - 1, 1 << 32, self.pf.P - (1 << 32))
        return tuple(self.rng.choice(edges) if self.rng.random() < 0.3 else self.rng.randrange(self.pf.P)
                     for _ in range(3))

    def ecols(self, a):
        """(3, n) uint64 array -> list of host E tuples."""
        return [tuple(int(a[l, i]) for l in range(3)) for i in range(a.shape[1])]

    def earr(self, xs):
        return np.array([[x[l] for x in xs] for l in range(3)], dtype=np.uint64).reshape(3, len(xs))

    def test_retired_v1_package_is_gone(self):
        pkg = os.path.join(ROOT, FORBIDDEN)                 # untracked leftovers (__pycache__, a built .so) are harmless
        py = [f for f in os.listdir(pkg) if f.endswith(".py")] if os.path.isdir(pkg) else []
        self.assertEqual(py, [], f"{FORBIDDEN}/ is retired and must not come back")

    def test_constants(self):
        self.assertEqual(self.pf.P, self.ref.P)
        self.assertEqual(self.pf.P, (1 << 64) - (1 << 32) + 1)
        self.assertEqual((self.pf.ZERO, self.pf.ONE), (self.ref.ZERO3, self.ref.ONE3))

    def test_host_scalars(self):
        pf, ref = self.pf, self.ref
        for _ in range(200):
            a, b = self.edge_e(), self.edge_e()
            self.assertEqual(pf.hadd(a, b), ref.e_add(a, b))
            self.assertEqual(pf.hsub(a, b), ref.e_sub(a, b))
            self.assertEqual(pf.hneg(a), ref.e_neg(a))
            self.assertEqual(pf.hmul(a, b), ref.e_mul(a, b))
            self.assertEqual(pf.hscal(a[0], b), ref.e_mul(ref.e_from_fp(a[0]), b))
            if a != pf.ZERO:
                self.assertEqual(pf.hinv(a), ref.e_inv(a))
                self.assertEqual(pf.hmul(a, pf.hinv(a)), pf.ONE)
            self.assertEqual(pf.eq1(a, b), ref.eq_pt([a], [b]))
        a = self.rnd_e()
        self.assertEqual(pf.hpow(a, 12345), ref.e_pow(a, 12345))
        for x in (-5, 0, 7, -(1 << 63), (1 << 64) + 3):
            self.assertEqual(pf.hf(x), ref.e_from_fp(x))
        for d in (1, 2, 4, 7):
            vals = [self.rnd_e() for _ in range(d + 1)]
            r = self.rnd_e()
            self.assertEqual(pf.lagrange_eval(vals, r), ref.lagrange_eval(vals, r))
        for n in (0, 1, 5, 7, 12):                          # n >= 6 takes the native path when it is loaded
            a = [self.rnd_e() for _ in range(n)]
            b = [self.rnd_e() for _ in range(n)]
            self.assertEqual(pf.eq_pt(a, b), ref.eq_pt(a, b))
        with self.assertRaises(ZeroDivisionError):
            pf.hinv(pf.ZERO)

    def test_rand_field_uniform_range_and_csprng(self):
        pf = self.pf
        os.environ["FPN_TEST_RNG_SEED"] = "123"        # must be ignored by the prover field
        try:
            a, b = pf.rand_field(4096), pf.rand_field(4096)
        finally:
            del os.environ["FPN_TEST_RNG_SEED"]
        self.assertEqual(a.dtype, np.uint64)
        self.assertTrue((a < np.uint64(pf.P)).all())
        self.assertFalse(np.array_equal(a, b))
        self.assertEqual(pf.CPU.rand_e(8).shape, (3, 8))
        self.assertEqual(len(pf.rand_ext()), 3)

    def test_cpu_backend_matches_reference(self):
        pf, ref, X = self.pf, self.ref, self.pf.CPU
        for n in (1, 64, 4097):                             # >= 4096 exercises the native base-field kernels if loaded
            xa = [self.edge_e() for _ in range(n)]
            xb = [self.edge_e() for _ in range(n)]
            a, b = self.earr(xa), self.earr(xb)
            c = self.rnd_e()
            self.assertEqual(self.ecols(X.emul(a, b)), [ref.e_mul(x, y) for x, y in zip(xa, xb)])
            self.assertEqual(self.ecols(X.eadd(a, b)), [ref.e_add(x, y) for x, y in zip(xa, xb)])
            self.assertEqual(self.ecols(X.esub(a, b)), [ref.e_sub(x, y) for x, y in zip(xa, xb)])
            self.assertEqual(self.ecols(X.escale(a, c)), [ref.e_mul(x, c) for x in xa])
            self.assertEqual(self.ecols(X.escale(a, (c[0], 0, 0))), [ref.e_mul(x, (c[0], 0, 0)) for x in xa])
            self.assertEqual(self.ecols(X.einv(a)), [ref.e_inv(x) if x != ref.ZERO3 else ref.ZERO3 for x in xa])
            self.assertEqual([int(v) for v in X.mul(a[0], b[0])], [ref.fp_mul(x[0], y[0]) for x, y in zip(xa, xb)])
            self.assertEqual([int(v) for v in X.add(a[0], b[0])], [ref.fp_add(x[0], y[0]) for x, y in zip(xa, xb)])
            self.assertEqual([int(v) for v in X.sub(a[0], b[0])], [ref.fp_sub(x[0], y[0]) for x, y in zip(xa, xb)])
            esum = ref.ZERO3
            for x in xa:
                esum = ref.e_add(esum, x)
            self.assertEqual(X.esum(a), esum)
            self.assertEqual(X.bsum(a[0]), esum[0])
            dot = ref.ZERO3
            for x, y in zip(xa, xb):
                dot = ref.e_add(dot, ref.e_mul(x, y))
            self.assertEqual(X.edot_dev(a, b), dot)
        xa = [self.rnd_e() for _ in range(32)]
        a = self.earr(xa)
        c = self.rnd_e()
        folded = [ref.e_add(xa[2 * i], ref.e_mul(c, ref.e_sub(xa[2 * i + 1], xa[2 * i]))) for i in range(16)]
        self.assertEqual(self.ecols(X.efold(a, c)), folded)
        self.assertEqual(self.ecols(X.fold(a, c)), folded)
        for k in (0, 1, 5):
            r = [self.rnd_e() for _ in range(k)]
            # variable 0 = least significant bit of x
            want = [ref.eq_pt(r, [(((x >> j) & 1), 0, 0) for j in range(k)]) for x in range(1 << k)]
            self.assertEqual(self.ecols(X.eq_table(r)), want)
        f = pf.rand_field(3 * 16).reshape(3, 16)
        n0 = 4 * 16
        w = pow(7, (ref.P - 1) // n0, ref.P)
        cw = X.encode(f, 4)
        for l in range(3):
            coef = [int(v) for v in f[l]]
            want = [sum(ref.fp_mul(cj, pow(w, i * j, ref.P)) for j, cj in enumerate(coef)) % ref.P for i in range(n0)]
            self.assertEqual([int(v) for v in cw[l]], want)
        self.assertEqual([int(v) for v in X.fromi(np.array([-1, 0, 5, -(1 << 62)]))],
                         [ref.P - 1, 0, 5, ref.P - (1 << 62)])
        self.assertEqual(self.ecols(X.ext(np.array([3, 4], dtype=np.uint64))), [(3, 0, 0), (4, 0, 0)])

    def test_native_is_optional(self):
        lib = self.pf.native()                                       # resolves without raising either way
        self.assertIs(lib, self.pf.native())
        self.assertIs(self.pf.backend("numpy"), self.pf.CPU)
        with self.assertRaises(ValueError):
            self.pf.backend("cupy")


if __name__ == "__main__":
    unittest.main()
