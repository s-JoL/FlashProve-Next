#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Rust `fpn-verify` + Detached Python tests for In-Circuit Poseidon2-Goldilocks Provenance
(`prover/fpn_prover/circuit/poseidon2_merkle.py`) inside `FPN2` Relation 2 v2 (`Q = 128`).

Verifies:
  1. Honest seed-derived sponge-leaf + binary Merkle path openings verify `VERIFIED` in BOTH
     zero-dependency Rust `fpn-verify --public-inputs ...` AND detached Python `fpn_verify_ref`;
  2. Tampered `model_id` root (`Public(0..3)`) -> REJECTED by both;
  3. Tampered `spot_seed` (`Public(4..7)`) -> REJECTED by both;
  4. 1-bit flip in absorbed message word -> REJECTED by both;
  5. Cherry-picking a DIFFERENT valid leaf from the SAME tree (`leaf_idx != spot_seed_leaf`) -> REJECTED by both!
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "prover", ROOT / "verifier" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prover.fpn_prover.circuit import dsl as G, dsl as Z  # noqa: E402
from fpn_verify_ref.relation2 import verify_relation2 as py_verify_r2  # noqa: E402
from fpn_verify_ref.verify import Reject  # noqa: E402
from prover.fpn_prover.backend import relation2 as R2  # noqa: E402
from prover.fpn_prover.circuit import poseidon2_merkle as P2M  # noqa: E402

RUST_BIN = ROOT / "core" / "target" / "release" / "fpn-verify"


def _verify_dual(container: bytes, desc: bytes, pub_bytes: bytes, root: bytes, stmt_dig: bytes) -> str:
    try:
        v_py = py_verify_r2(
            container, desc, raw_pub=pub_bytes,
            expected_circuit_root=root, expected_stmt_digest=stmt_dig,
        )
    except Reject as e:
        v_py = f"REJECTED: {e.code}"

    with tempfile.TemporaryDirectory() as td:
        p_c = Path(td) / "proof.fpn2"
        p_d = Path(td) / "desc.bin"
        p_p = Path(td) / "pub.bin"
        p_c.write_bytes(container)
        p_d.write_bytes(desc)
        p_p.write_bytes(pub_bytes)
        res = subprocess.run(
            [str(RUST_BIN), str(p_c), "--circuit-desc", str(p_d), "--public-inputs", str(p_p),
             "--circuit-root", root.hex(), "--stmt-digest", stmt_dig.hex()],
            capture_output=True, text=True, timeout=30,
        )
        v_rs = (res.stdout.strip() or res.stderr.strip()).splitlines()[-1]
    assert v_rs == v_py, f"Rust ({v_rs}) != Python ({v_py})"
    return v_rs


def _build_and_prove_merkle_test(
    tree: P2M.Poseidon2Tree,
    tiles_words: np.ndarray,
    spot_seed: np.ndarray,
    *,
    n_items: int = 2,
    n_sponge_blocks: int = 2,
    cherry_pick_wrong_leaf: bool = False,
    flip_msg_bit: bool = False,
):
    ctx = G.Ctx(True)
    cir = ctx.cir
    tx_128 = np.arange(128, dtype=np.int64)
    lk = cir.lookups["rng128"] = Z.Lookup("rng128")
    lk.table = (7, [Z.Ex.atom(Z.IndexP(list(range(7)), 1))])
    lk.table_vals = [tx_128]
    lk.mult = cir.vec("mult:rng128", 7, 128, phase=1, tail=0)

    root = tree.root
    pub_vals = [int(x) for x in root] + [int(x) for x in spot_seed]
    root_atoms = [R2.PublicAtom(i, pub_vals[i]) for i in range(4)]
    seed_atoms = [R2.PublicAtom(4 + i, pub_vals[4 + i]) for i in range(4)]

    msgs = np.zeros((n_items, n_sponge_blocks, 8), dtype=np.uint64)
    sibs = np.zeros((n_items, tree.depth, 4), dtype=np.uint64)
    dirs = np.zeros((n_items, tree.depth), dtype=np.uint8)
    for s in range(n_items):
        w0, _ = P2M.derive_spot_draw(spot_seed, s)
        idx = w0 & ((1 << tree.depth) - 1)
        if cherry_pick_wrong_leaf and s == 0:
            idx = (idx + 1) & ((1 << tree.depth) - 1)
        msgs[s] = tiles_words[idx].reshape(n_sponge_blocks, 8)
        if flip_msg_bit and s == 0:
            msgs[s, 0, 0] ^= np.uint64(1)
        sibs[s], dirs[s] = tree.open(idx)

    P2M.add_seed_merkle_openings_region(
        ctx, "p2w",
        n_items=n_items, n_sponge_blocks=n_sponge_blocks, tree_depth=tree.depth,
        spot_seed_pub_atoms=seed_atoms, root_pub_atoms=root_atoms,
        msg_words_3d=msgs, siblings_3d=sibs, dir_bits_2d=dirs,
        spot_seed_vals=spot_seed,
    )
    art = R2.prove_relation2_multiphase(
        cir, [(1, 0, None)], {}, b"p2-merkle-v2-test",
        public_vals=pub_vals, queries=128, gkr_masks=8,
        rng=np.random.default_rng(1234),
    )
    return art, pub_vals


def test_poseidon2_merkle_provenance_rust_and_python_e2e():
    rng = np.random.default_rng(777)
    depth = 4
    n_leaves = 1 << depth
    n_sponge_blocks = 2
    # Build 16 random tiles of 64 signed 14-bit weights -> pack4 -> 16 Goldilocks words (2 sponge blocks)
    raw_tiles = rng.integers(-4096, 4096, size=(n_leaves, 64), dtype=np.int64)
    tiles_words = np.stack([P2M.pack4_i15(raw_tiles[i]) for i in range(n_leaves)], axis=0)
    leaves = P2M.sponge_hash_batch(tiles_words)
    tree = P2M.Poseidon2Tree.build(leaves, depth=depth)

    spot_seed = np.array([111111, 222222, 333333, 444444], dtype=np.uint64)

    # 1. Honest proof -> VERIFIED in both Rust and Python!
    art, pub_vals = _build_and_prove_merkle_test(tree, tiles_words, spot_seed)
    assert len(art.container) == 8 * 1024 * 1024
    assert _verify_dual(art.container, art.desc, art.public_inputs, art.circuit_root, art.stmt_digest) == "VERIFIED"

    # 2. Tampered model_id root in public_inputs -> REJECTED!
    bad_root_pub = R2.encode_public_inputs([pub_vals[0] ^ 1] + pub_vals[1:])
    assert _verify_dual(art.container, art.desc, bad_root_pub, art.circuit_root, art.stmt_digest).startswith("REJECTED:")

    # 3. Tampered spot_seed in public_inputs -> REJECTED!
    bad_seed_pub = R2.encode_public_inputs(pub_vals[:4] + [pub_vals[4] ^ 1] + pub_vals[5:])
    assert _verify_dual(art.container, art.desc, bad_seed_pub, art.circuit_root, art.stmt_digest).startswith("REJECTED:")

    # 4. Cherry-pick a DIFFERENT valid leaf from the SAME tree -> REJECTED!
    old_f = Z.FORCE
    Z.FORCE = True
    try:
        art_cp, _ = _build_and_prove_merkle_test(tree, tiles_words, spot_seed, cherry_pick_wrong_leaf=True)
        art_fl, _ = _build_and_prove_merkle_test(tree, tiles_words, spot_seed, flip_msg_bit=True)
    finally:
        Z.FORCE = old_f
    assert _verify_dual(art_cp.container, art_cp.desc, art_cp.public_inputs, art.circuit_root, art_cp.stmt_digest) == "REJECTED: E_SUMCHECK"
    assert _verify_dual(art_fl.container, art_fl.desc, art_fl.public_inputs, art.circuit_root, art_fl.stmt_digest) == "REJECTED: E_SUMCHECK"


def test_canonical_goldilocks_seed_split_boundaries():
    """Directly verify MINOR #6 fix on BOTH `mod_n=None` (power-of-2 bit-split) AND `mod_n=37` (uniform modular draw):
      - `P - 2` -> ACCEPTED (complete)
      - `P - 1` -> ACCEPTED (complete! Previously rejected by old MAX_HI = (P-1)/2^b - 1!)
      - `P`     -> REJECTED (sound! Forbids Goldilocks wraparound `P == 0 mod P`!)
    """
    from prover.fpn_prover.backend.field import P

    def _run_boundary(w0_val: int, mod_n: int | None, force_wrap_P: bool = False) -> bool:
        seed_bits = 10
        ctx = G.Ctx(True)
        cir = ctx.cir
        tx_128 = np.arange(128, dtype=np.int64)
        lk = cir.lookups["rng128"] = Z.Lookup("rng128")
        lk.table = (7, [Z.Ex.atom(Z.IndexP(list(range(7)), 1))])
        lk.table_vals = [tx_128]
        lk.mult = cir.vec("mult:rng128", 7, 128, phase=1, tail=0)

        sp = ctx.space("bnd", [("s", 2), ("r", 4)], padded=False, content=32)
        ind_r0 = sp.ind(r=0)
        item_bases = np.array([0, 16], dtype=np.int64)
        val_arr = np.zeros(32, dtype=np.uint64)
        slo_arr = np.zeros(32, dtype=np.uint64)
        shi_arr = np.zeros(32, dtype=np.uint64)
        w0_mod = w0_val % P
        val_arr[item_bases] = np.uint64(w0_mod)
        if mod_n is None:
            slo_arr[item_bases] = np.uint64(w0_val & ((1 << seed_bits) - 1))
            shi_arr[item_bases] = np.uint64(w0_val >> seed_bits)
        else:
            slo_arr[item_bases] = np.uint64(w0_val % mod_n)
            shi_arr[item_bases] = np.uint64(w0_val // mod_n)

        c_val = sp.col("val", val_arr, phase=1)
        c_slo = sp.col("slo", slo_arr, phase=1)
        c_shi = sp.col("shi", shi_arr, phase=1)
        for k in range(2):
            lv = ((slo_arr >> np.uint64(7 * k)) & np.uint64(127)).astype(np.int64)
            lc = sp.col(f"slo_l{k}", lv, phase=1)
            cir.lookup("rng128", sp.nv, [lc.ex], sel=sp.sel(), vals=[lv], sel_vals=np.ones(32, dtype=np.int64))
            if k == 0:
                l0 = lc
            else:
                sp.zero(ind_r0 * (c_slo.ex - (l0.ex + Z.Ex.const(128) * lc.ex)), tag="slo.recomp")
                top_sl = np.zeros(32, dtype=np.int64)
                top_sl[item_bases] = 7 - lv[item_bases]
                ct = sp.col("slo_top_sl", top_sl, phase=1)
                sp.zero(ind_r0 * (ct.ex - (Z.Ex.const(7) - lc.ex)), tag="slo.top_cap")
                cir.lookup("rng128", sp.nv, [ct.ex], sel=sp.sel(), vals=[top_sl], sel_vals=np.ones(32, dtype=np.int64))

        old_f = Z.FORCE
        Z.FORCE = force_wrap_P
        try:
            P2M.add_canonical_goldilocks_split(
                ctx, sp, name="bnd", ind_r0=ind_r0, val_ex=c_val.ex,
                w0_all=np.array([w0_val, w0_val], dtype=np.uint64 if w0_val < (1 << 64) else object),
                item_bases=item_bases, n_content=32,
                c_slo=c_slo, c_shi=c_shi, seed_lo_arr=slo_arr, seed_hi_arr=shi_arr,
                seed_bits=seed_bits, mod_n=mod_n, range_lookup_name="rng128",
            )
            art = R2.prove_relation2_multiphase(
                cir, [(1, 0, None)], {}, b"bnd-split-test",
                public_vals=[], queries=128, gkr_masks=8, rng=np.random.default_rng(7),
            )
        finally:
            Z.FORCE = old_f
        res = _verify_dual(art.container, art.desc, art.public_inputs, art.circuit_root, art.stmt_digest)
        return res == "VERIFIED"

    for mod_n in (None, 37):
        assert _run_boundary(P - 2, mod_n) is True, f"P-2 must verify for mod_n={mod_n}"
        assert _run_boundary(P - 1, mod_n) is True, f"P-1 must verify for mod_n={mod_n}"
        assert _run_boundary(P, mod_n, force_wrap_P=True) is False, f"excluded P must be rejected for mod_n={mod_n}"

