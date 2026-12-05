# SPDX-License-Identifier: Apache-2.0
"""In-Circuit Poseidon2-Goldilocks Provenance Gadget (`model_id` / `trace_root` / `dfa_root` / `spot_seed`).

Uses the exact audited Plonky3 Goldilocks width-12 Poseidon2 permutation (`prover.fpn_prover.backend.poseidon2`:
`T = 12, RATE = 8, R_F = 8, R_P = 22, x^7`) both off-circuit (GPU/C++/NumPy tree construction) and
in-circuit (`G.PoseRegion`, degree-7 polynomial constraints, 0 lookup tables, 0 Phase-2 cells).

Provides cryptographic provenance inside `FPN2` Relation 2 v2 (`DESC_VERSION_V2 = 2`, `Q >= 128`):
  1. **Seed-derived coordinates:** `O_0 = Poseidon2(Public(spot_seed_0..3), draw_idx, ..., TAG_DRAW)[0]`;
     low `depth` bits of `O_0` directly constrain the Merkle leaf index `dir_bits[0..depth-1]` (with
     exact 64-bit decomposition `O_0 = sum_{b<depth} 2^b * dir_b + 2^depth * hi`, `0 <= hi < 2^(64-depth)`
     enforced via `[0, 128)` FracLogUp-GKR -> zero modular wraparound!).
  2. **Lossless 4×15-bit packed sponge:** packs signed 14-bit integers `[-8192, +8192]` via
     `w_bias = w + 16384 in [0, 32768)` into 60-bit Goldilocks words (`< P`), absorbed at 8 words (32
     scalars) per Poseidon2 row, producing a 4-element leaf digest.
  3. **Fixed-depth binary Merkle path verification:** verifies `depth` Poseidon2 2-to-1 compression rows
     against `Public(root_0..3)` (`model_id`, `trace_root`, or `dfa_root`) with 0 B of leaves, siblings,
     or leaf indices disclosed outside the proof.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backend import poseidon2 as PS
from . import dsl as G
from . import dsl as Z
from ..backend import relation2 as R2
from ..backend.field import CPU, P

TAG_NODE = PS.TAG_NODE          # 1: 2-to-1 Merkle compression
TAG_SPONGE = PS.TAG_SPONGE      # 2: sponge leaf absorb
TAG_DRAW = 3                    # 3: spot_seed -> draw coordinate PRG

PACK_BIAS = 16384               # signed [-16384, +16383] -> unsigned [0, 32767] (15 bits)
PACK_BITS = 15
PACK_SHIFT1 = 1 << 15
PACK_SHIFT2 = 1 << 30
PACK_SHIFT3 = 1 << 45
WORDS_PER_PERM = PS.RATE        # 8 Goldilocks words = 32 packed 15-bit scalars per Poseidon2 row!
SCALARS_PER_PERM = WORDS_PER_PERM * 4


def _p2_backend(B=None):
    if B is not None:
        return B
    return CPU


def pack4_i15(vals: np.ndarray) -> np.ndarray:
    """Losslessly pack 1D int64 array (length multiple of 4, entries in [-16384, 16383]) into uint64 words (< 2^60 < P)."""
    v = np.asarray(vals, dtype=np.int64).reshape(-1)
    if v.size % 4 != 0:
        pad = 4 - (v.size % 4)
        v = np.concatenate([v, np.zeros(pad, dtype=np.int64)])
    vb = v + PACK_BIAS
    if int(vb.min()) < 0 or int(vb.max()) >= (1 << PACK_BITS):
        raise ValueError(f"pack4_i15 out of signed 15-bit range: min={int(v.min())}, max={int(v.max())}")
    u = vb.astype(np.uint64).reshape(-1, 4)
    return (
        u[:, 0]
        | (u[:, 1] << np.uint64(15))
        | (u[:, 2] << np.uint64(30))
        | (u[:, 3] << np.uint64(45))
    )


def sponge_hash_words(words_u64: np.ndarray, *, domain: int = 0, B=None) -> tuple[np.ndarray, np.ndarray]:
    """Hash a 1D uint64 array of words (padded to multiple of 8) via Poseidon2 sponge.

    Returns `(digest_4: uint64[4], perm_inputs: uint64[12, n_blocks])` where `perm_inputs[:, b]` is the
    exact 12-lane state entering permutation `b`.
    """
    Bk = _p2_backend(B)
    w = np.asarray(words_u64, dtype=np.uint64).reshape(-1)
    if w.size == 0:
        w = np.zeros(WORDS_PER_PERM, dtype=np.uint64)
    elif w.size % WORDS_PER_PERM != 0:
        w = np.concatenate([w, np.zeros(WORDS_PER_PERM - (w.size % WORDS_PER_PERM), dtype=np.uint64)])
    n_blk = w.size // WORDS_PER_PERM
    blocks = w.reshape(n_blk, WORDS_PER_PERM)

    perm_inputs = np.zeros((12, n_blk), dtype=np.uint64)
    st = np.zeros((12, 1), dtype=np.uint64)
    st[10, 0] = np.uint64(domain % P)
    st[11, 0] = np.uint64(TAG_SPONGE)
    for b in range(n_blk):
        for j in range(WORDS_PER_PERM):
            st[j, 0] = np.uint64((int(st[j, 0]) + int(blocks[b, j])) % P)
        perm_inputs[:, b] = st[:, 0]
        out = PS.permute(Bk.asarray(st), Bk, trace=False)
        st = np.asarray(Bk.tonumpy(out), dtype=np.uint64)
    return st[:4, 0].copy(), perm_inputs


def sponge_hash_batch(words_2d: np.ndarray, *, domain: int = 0, B=None) -> np.ndarray:
    """Fast batched Poseidon2 sponge over `(N, n_words)` uint64 array (fused GPU or C++ accelerated!).
    Returns `(N, 4)` uint64 digests."""
    Bk = _p2_backend(B)
    if getattr(Bk, "name", "") == "cupy" and hasattr(Bk, "p2_sponge_batch"):
        xp = Bk.xp
        if isinstance(words_2d, xp.ndarray):
            N, nw = int(words_2d.shape[0]), int(words_2d.shape[1])
            w_in = words_2d
            if nw % WORDS_PER_PERM != 0:
                pad = WORDS_PER_PERM - (nw % WORDS_PER_PERM)
                w_in = xp.concatenate([words_2d, xp.zeros((N, pad), dtype=xp.uint64)], axis=1)
            return Bk.p2_sponge_batch(w_in, PS._RC_FLAT, PS._DIAG, domain, TAG_SPONGE)
        w = np.asarray(words_2d, dtype=np.uint64)
        if w.ndim != 2:
            raise ValueError("words_2d must have shape (N, n_words)")
        N, nw = w.shape
        if nw % WORDS_PER_PERM != 0:
            pad = WORDS_PER_PERM - (nw % WORDS_PER_PERM)
            w = np.concatenate([w, np.zeros((N, pad), dtype=np.uint64)], axis=1)
        return Bk.p2_sponge_batch(w, PS._RC_FLAT, PS._DIAG, domain, TAG_SPONGE)
    w = np.asarray(words_2d, dtype=np.uint64)
    if w.ndim != 2:
        raise ValueError("words_2d must have shape (N, n_words)")
    N, nw = w.shape
    if nw % WORDS_PER_PERM != 0:
        pad = WORDS_PER_PERM - (nw % WORDS_PER_PERM)
        w = np.concatenate([w, np.zeros((N, pad), dtype=np.uint64)], axis=1)
        nw = w.shape[1]
    n_blk = nw // WORDS_PER_PERM

    w_u64 = np.ascontiguousarray(w % np.uint64(P), dtype=np.uint64)
    st = np.zeros((12, N), dtype=np.uint64)
    st[10, :] = np.uint64(domain % P)
    st[11, :] = np.uint64(TAG_SPONGE)
    st_d = Bk.asarray(st)
    for b in range(n_blk):
        blk = np.ascontiguousarray(w_u64[:, b * WORDS_PER_PERM:(b + 1) * WORDS_PER_PERM].T, dtype=np.uint64)
        blk_d = Bk.asarray(blk)
        st_d[:WORDS_PER_PERM] = Bk.add(st_d[:WORDS_PER_PERM], blk_d)
        st_d = PS.permute(st_d, Bk, trace=False)
    out = np.asarray(Bk.tonumpy(st_d), dtype=np.uint64)
    return np.ascontiguousarray(out[:4, :].T, dtype=np.uint64)


def derive_spot_draw(spot_seed_4: np.ndarray, draw_idx: int, *, domain: int = 0, B=None) -> tuple[int, np.ndarray]:
    """Compute `Poseidon2(spot_seed[0..3], draw_idx, 0..0, domain, TAG_DRAW)` -> `(word0, perm_in_12)`."""
    Bk = _p2_backend(B)
    st = np.zeros((12, 1), dtype=np.uint64)
    st[:4, 0] = np.asarray(spot_seed_4, dtype=np.uint64) % np.uint64(P)
    st[4, 0] = np.uint64(draw_idx % P)
    st[10, 0] = np.uint64(domain % P)
    st[11, 0] = np.uint64(TAG_DRAW)
    out = PS.permute(Bk.asarray(st), Bk, trace=False)
    out_np = np.asarray(Bk.tonumpy(out), dtype=np.uint64)
    return int(out_np[0, 0]), st[:, 0].copy()


@dataclass
class Poseidon2Tree:
    """Fixed-depth binary Poseidon2-Goldilocks Merkle tree (4-element digests, `TAG_NODE = 1`)."""
    depth: int
    n_leaves: int
    levels: list[np.ndarray]    # levels[0] shape (n_leaves, 4), ..., levels[depth] shape (1, 4)

    @property
    def root(self) -> np.ndarray:
        return self.levels[self.depth][0].copy()

    @classmethod
    def build(cls, leaves: np.ndarray, depth: int, *, B=None) -> "Poseidon2Tree":
        Bk = _p2_backend(B)
        lf = np.asarray(leaves, dtype=np.uint64)
        if lf.ndim != 2 or lf.shape[1] != 4:
            raise ValueError(f"leaves must have shape (N, 4), got {lf.shape}")
        n_full = 1 << depth
        if lf.shape[0] > n_full:
            raise ValueError(f"{lf.shape[0]} leaves exceed 2^{depth} = {n_full}")
        if lf.shape[0] < n_full:
            pad = np.zeros((n_full - lf.shape[0], 4), dtype=np.uint64)
            lf = np.concatenate([lf, pad], axis=0)
        if getattr(Bk, "name", "") == "cupy" and hasattr(Bk, "p2_merkle_tree"):
            levels = Bk.p2_merkle_tree(lf, depth, PS._RC_FLAT, PS._DIAG, TAG_NODE)
            return cls(depth=depth, n_leaves=n_full, levels=levels)
        levels = [np.ascontiguousarray(lf, dtype=np.uint64)]
        cur = levels[0]
        for _d in range(depth):
            n_par = cur.shape[0] // 2
            st = np.zeros((12, n_par), dtype=np.uint64)
            st[0:4, :] = cur[0::2].T
            st[4:8, :] = cur[1::2].T
            st[11, :] = np.uint64(TAG_NODE)
            out = PS.permute(Bk.asarray(st), Bk, trace=False)
            cur = np.ascontiguousarray(np.asarray(Bk.tonumpy(out), dtype=np.uint64)[:4, :].T, dtype=np.uint64)
            levels.append(cur)
        return cls(depth=depth, n_leaves=n_full, levels=levels)

    def open(self, leaf_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(siblings: uint64[depth, 4], dir_bits: uint8[depth])` for `leaf_idx`."""
        if not (0 <= leaf_idx < self.n_leaves):
            raise ValueError(f"leaf_idx {leaf_idx} out of [0, {self.n_leaves})")
        sibs = np.zeros((self.depth, 4), dtype=np.uint64)
        dirs = np.zeros(self.depth, dtype=np.uint8)
        idx = leaf_idx
        for d in range(self.depth):
            dirs[d] = idx & 1
            sibs[d] = self.levels[d][idx ^ 1]
            idx >>= 1
        return sibs, dirs

    @staticmethod
    def verify_path(leaf: np.ndarray, sibs: np.ndarray, dirs: np.ndarray, root: np.ndarray, *, B=None) -> bool:
        Bk = _p2_backend(B)
        cur = np.asarray(leaf, dtype=np.uint64).copy()
        for d in range(len(dirs)):
            st = np.zeros((12, 1), dtype=np.uint64)
            if int(dirs[d]) == 0:
                st[0:4, 0] = cur
                st[4:8, 0] = sibs[d]
            else:
                st[0:4, 0] = sibs[d]
                st[4:8, 0] = cur
            st[11, 0] = np.uint64(TAG_NODE)
            out = PS.permute(Bk.asarray(st), Bk, trace=False)
            cur = np.asarray(Bk.tonumpy(out), dtype=np.uint64)[:4, 0]
        return bool(np.array_equal(cur, np.asarray(root, dtype=np.uint64)))


def add_canonical_goldilocks_split(
    ctx: G.Ctx,
    sp: G.Space,
    *,
    name: str,
    ind_r0,
    val_ex,
    w0_all: np.ndarray,
    item_bases: np.ndarray,
    n_content: int,
    c_slo,
    c_shi,
    seed_lo_arr: np.ndarray,
    seed_hi_arr: np.ndarray,
    seed_bits: int,
    mod_n: int | np.ndarray | None = None,
    range_lookup_name: str = "rng128",
):
    """Enforce exact canonical Goldilocks `< P` split of `val_ex` at `ind_r0`.

    - When `mod_n is None`: `val = seed_lo + 2^seed_bits * seed_hi` over Z with `0 <= val < P`
      (accepts `P - 2` and `P - 1`, rejects `P` and any wraparound).
    - When `mod_n` is an integer (`1 <= mod_n <= 2^seed_bits`): `val = q * mod_n + seed_lo` over Z
      with `0 <= seed_lo < mod_n <= 2^seed_bits` and `0 <= val < P` (accepts `P - 2` and `P - 1`,
      rejects `P` and any wraparound). Returns the `c_mod_n` column so callers can bind it to an
      authenticated record count.
    """
    n_items = len(item_bases)
    sel_not_r0 = sp.sel() - ind_r0

    def _add_u_range_exact(tag_pfx: str, col, vals_u64: np.ndarray, n_bits: int):
        n_limbs = (n_bits + 6) // 7
        top_bits = n_bits - 7 * (n_limbs - 1)
        top_max = (1 << top_bits) - 1
        limbs_c = []
        tmp = vals_u64.copy()
        for k in range(n_limbs):
            lk_vals = (tmp & np.uint64(127)).astype(np.int64)
            tmp = tmp >> np.uint64(7)
            lc = sp.col(f"{tag_pfx}.l{k}", lk_vals, phase=1)
            ctx.cir.lookup(range_lookup_name, sp.nv, [lc.ex], sel=sp.sel(), vals=[lk_vals],
                           sel_vals=np.ones(sp.content, dtype=np.int64))
            sp.zero(sel_not_r0 * lc.ex, tag=f"{name}.{tag_pfx}.l{k}.zoff")
            limbs_c.append(lc)
        if top_max < 127:
            top_vals = (vals_u64 >> np.uint64(7 * (n_limbs - 1))) & np.uint64(127)
            top_sl = np.zeros(n_content, dtype=np.int64)
            for s in range(n_items):
                base = int(item_bases[s])
                tv = int(top_vals[base])
                if tv > top_max:
                    if not Z.FORCE:
                        raise Z.ProofError(f"{tag_pfx} top limb {tv} > {top_max}")
                    top_sl[base] = 0
                else:
                    top_sl[base] = top_max - tv
            c_tsl = sp.col(f"{tag_pfx}.top_sl", top_sl, phase=1)
            sp.zero(ind_r0 * (c_tsl.ex - (Z.Ex.const(top_max) - limbs_c[-1].ex)), tag=f"{name}.{tag_pfx}.top_cap")
            sp.zero(sel_not_r0 * c_tsl.ex, tag=f"{name}.{tag_pfx}.top_sl.zoff")
            ctx.cir.lookup(range_lookup_name, sp.nv, [c_tsl.ex], sel=sp.sel(), vals=[top_sl],
                           sel_vals=np.ones(sp.content, dtype=np.int64))
        recomp = Z.Ex.const(0)
        for k, lc in enumerate(limbs_c):
            recomp = recomp + Z.Ex.const((1 << (7 * k)) % P) * lc.ex
        sp.zero(ind_r0 * (col.ex - recomp), tag=f"{name}.{tag_pfx}.recomp")

    sp.zero(sel_not_r0 * c_slo.ex, tag=f"{name}.slo.zoff")
    sp.zero(sel_not_r0 * c_shi.ex, tag=f"{name}.shi.zoff")
    _add_u_range_exact("slo", c_slo, seed_lo_arr, seed_bits)

    if mod_n is None:
        sp.zero(ind_r0 * (val_ex - (c_slo.ex + Z.Ex.const((1 << seed_bits) % P) * c_shi.ex)),
                tag=f"{name}.seed.split")
        BOUND_HI = (1 << (64 - seed_bits)) - (1 << (32 - seed_bits))
        n_hi_bits = 64 - seed_bits
        _add_u_range_exact("shi", c_shi, seed_hi_arr, n_hi_bits)
        is_max_hi_arr = np.zeros(n_content, dtype=np.uint8)
        hi_cap_sl = np.zeros(n_content, dtype=np.uint64)
        for s in range(n_items):
            base = int(item_bases[s])
            hi_v = int(seed_hi_arr[base])
            lo_v = int(seed_lo_arr[base])
            if hi_v == BOUND_HI and lo_v == 0:
                is_max_hi_arr[base] = 1
                hi_cap_sl[base] = np.uint64(0)
            elif hi_v <= BOUND_HI - 1:
                is_max_hi_arr[base] = 0
                hi_cap_sl[base] = np.uint64((BOUND_HI - 1) - hi_v)
            else:
                if not Z.FORCE:
                    raise Z.ProofError(f"seed split ({hi_v}, {lo_v}) exceeds canonical P-1")
                is_max_hi_arr[base] = 0
                hi_cap_sl[base] = np.uint64(((BOUND_HI - 1) - hi_v) % P)
        c_imh = sp.col("shi_is_max", is_max_hi_arr, phase=1)
        c_hcsl = sp.col("shi_cap_sl", hi_cap_sl, phase=1)
        sp.zero(sel_not_r0 * c_imh.ex, tag=f"{name}.shi.max.zoff")
        sp.zero(sel_not_r0 * c_hcsl.ex, tag=f"{name}.shi.cap.zoff")
        sp.zero(ind_r0 * c_imh.ex * (c_imh.ex - Z.Ex.const(1)), tag=f"{name}.shi.max_bool")
        sp.zero(ind_r0 * c_imh.ex * (c_shi.ex - Z.Ex.const(BOUND_HI % P)), tag=f"{name}.shi.max_eq")
        sp.zero(ind_r0 * c_imh.ex * c_slo.ex, tag=f"{name}.shi.max_lo0")
        sp.zero(ind_r0 * (c_hcsl.ex - (Z.Ex.const((BOUND_HI - 1) % P) + c_imh.ex - c_shi.ex)),
                tag=f"{name}.shi.cap")
        _add_u_range_exact("shi_cap_sl", c_hcsl, hi_cap_sl, n_hi_bits)
        return None

    # Modular draw (bias <= (mod_n-1)/P < 2^-48): val = q * c_mod_n + seed_lo over Z, 0 <= seed_lo < c_mod_n <= 2^seed_bits, val < P!
    if isinstance(mod_n, np.ndarray):
        mod_n_per_item = np.asarray(mod_n, dtype=np.int64).reshape(-1)
        if len(mod_n_per_item) != n_items:
            raise ValueError(f"per-item mod_n length {len(mod_n_per_item)} != n_items {n_items}")
    else:
        mod_n_per_item = np.full(n_items, int(mod_n), dtype=np.int64)
    max_n = 1 << seed_bits
    mod_n_arr = np.zeros(n_content, dtype=np.uint64)
    idx_sl_arr = np.zeros(n_content, dtype=np.uint64)
    ncap_sl_arr = np.zeros(n_content, dtype=np.uint64)
    q_lo_arr = np.zeros(n_content, dtype=np.uint64)
    q_hi_arr = np.zeros(n_content, dtype=np.uint64)
    low32_arr = np.zeros(n_content, dtype=np.uint64)
    carry_arr = np.zeros(n_content, dtype=np.uint64)
    hi32_arr = np.zeros(n_content, dtype=np.uint64)
    imh_arr = np.zeros(n_content, dtype=np.uint8)
    hi32_sl_arr = np.zeros(n_content, dtype=np.uint64)
    for s in range(n_items):
        n_val = int(mod_n_per_item[s])
        base = int(item_bases[s])
        w0_v = int(w0_all[s])
        idx_v = int(seed_lo_arr[base])
        q_v = int(seed_hi_arr[base])
        mod_n_arr[base] = np.uint64(n_val)
        idx_sl_arr[base] = np.uint64((n_val - 1 - idx_v) % P)
        ncap_sl_arr[base] = np.uint64((max_n - n_val) % P)
        ql = q_v & 0xFFFFFFFF
        qh = q_v >> 32
        t_lo = ql * n_val + idx_v
        l32 = t_lo & 0xFFFFFFFF
        car = t_lo >> 32
        h32 = qh * n_val + car
        q_lo_arr[base] = np.uint64(ql)
        q_hi_arr[base] = np.uint64(qh)
        low32_arr[base] = np.uint64(l32)
        carry_arr[base] = np.uint64(car)
        hi32_arr[base] = np.uint64(h32)
        if h32 == 0xFFFFFFFF and l32 == 0:
            imh_arr[base] = 1
            hi32_sl_arr[base] = np.uint64(0)
        elif h32 <= 0xFFFFFFFE:
            imh_arr[base] = 0
            hi32_sl_arr[base] = np.uint64(0xFFFFFFFE - h32)
        else:
            if not Z.FORCE:
                raise Z.ProofError(f"uniform draw ({h32}, {l32}) >= P")
            imh_arr[base] = 0
            hi32_sl_arr[base] = np.uint64((0xFFFFFFFE - h32) % P)
        if not Z.FORCE:
            assert w0_v == (h32 << 32) + l32

    c_mod_n = sp.col("mod_n", mod_n_arr, phase=1)
    c_idx_sl = sp.col("idx_sl", idx_sl_arr, phase=1)
    c_ncap_sl = sp.col("ncap_sl", ncap_sl_arr, phase=1)
    c_qlo = sp.col("q_lo", q_lo_arr, phase=1)
    c_qhi = sp.col("q_hi", q_hi_arr, phase=1)
    c_low32 = sp.col("low32", low32_arr, phase=1)
    c_carry = sp.col("carry", carry_arr, phase=1)
    c_hi32 = sp.col("hi32", hi32_arr, phase=1)
    c_imh = sp.col("hi32_is_max", imh_arr, phase=1)
    c_h32sl = sp.col("hi32_sl", hi32_sl_arr, phase=1)

    for nm_z, cc_z in (
        ("mod_n", c_mod_n), ("idx_sl", c_idx_sl), ("ncap_sl", c_ncap_sl),
        ("q_lo", c_qlo), ("q_hi", c_qhi), ("low32", c_low32),
        ("carry", c_carry), ("hi32", c_hi32), ("imh", c_imh), ("h32sl", c_h32sl),
    ):
        sp.zero(sel_not_r0 * cc_z.ex, tag=f"{name}.mod.{nm_z}.zoff")

    sp.zero(ind_r0 * (c_idx_sl.ex - (c_mod_n.ex - Z.Ex.const(1) - c_slo.ex)), tag=f"{name}.mod.idx_lt_n")
    sp.zero(ind_r0 * (c_ncap_sl.ex - (Z.Ex.const(max_n % P) - c_mod_n.ex)), tag=f"{name}.mod.n_le_cap")
    _add_u_range_exact("idx_sl", c_idx_sl, idx_sl_arr, seed_bits)
    _add_u_range_exact("ncap_sl", c_ncap_sl, ncap_sl_arr, seed_bits)
    sp.zero(ind_r0 * (c_shi.ex - (c_qlo.ex + Z.Ex.const((1 << 32) % P) * c_qhi.ex)), tag=f"{name}.mod.q_split")
    sp.zero(ind_r0 * (c_qlo.ex * c_mod_n.ex + c_slo.ex - (c_low32.ex + Z.Ex.const((1 << 32) % P) * c_carry.ex)),
            tag=f"{name}.mod.lo_mul")
    sp.zero(ind_r0 * (c_hi32.ex - (c_qhi.ex * c_mod_n.ex + c_carry.ex)), tag=f"{name}.mod.hi_mul")
    sp.zero(ind_r0 * (val_ex - (c_low32.ex + Z.Ex.const((1 << 32) % P) * c_hi32.ex)),
            tag=f"{name}.mod.o0_eq")
    _add_u_range_exact("q_lo", c_qlo, q_lo_arr, 32)
    _add_u_range_exact("q_hi", c_qhi, q_hi_arr, 32)
    _add_u_range_exact("low32", c_low32, low32_arr, 32)
    _add_u_range_exact("carry", c_carry, carry_arr, seed_bits)
    _add_u_range_exact("hi32", c_hi32, hi32_arr, 32)
    sp.zero(ind_r0 * c_imh.ex * (c_imh.ex - Z.Ex.const(1)), tag=f"{name}.mod.max_bool")
    sp.zero(ind_r0 * c_imh.ex * (c_hi32.ex - Z.Ex.const(0xFFFFFFFF)), tag=f"{name}.mod.max_eq")
    sp.zero(ind_r0 * c_imh.ex * c_low32.ex, tag=f"{name}.mod.max_lo0")
    sp.zero(ind_r0 * (c_h32sl.ex - (Z.Ex.const(0xFFFFFFFE) + c_imh.ex - c_hi32.ex)), tag=f"{name}.mod.hi32_cap")
    _add_u_range_exact("hi32_sl", c_h32sl, hi32_sl_arr, 32)
    return c_mod_n


def add_seed_merkle_openings_region(
    ctx: G.Ctx,
    name: str,
    *,
    n_items: int,
    n_sponge_blocks: int,
    tree_depth: int,
    spot_seed_pub_atoms: list[R2.PublicAtom],
    root_pub_atoms: list[R2.PublicAtom],
    msg_words_3d: np.ndarray,      # shape (n_items, n_sponge_blocks, 8) uint64
    siblings_3d: np.ndarray,       # shape (n_items, tree_depth, 4) uint64
    dir_bits_2d: np.ndarray,       # shape (n_items, tree_depth) uint8
    spot_seed_vals: np.ndarray,    # shape (4,) uint64
    domain_sponge: int = 0,
    domain_draw: int = 0,
    draw_idx_offset: int = 0,
    fixed_top_dir: int | None = None,
    fixed_top_bits: tuple[int, ...] | None = None,
    mod_n: int | np.ndarray | None = None,
    link_seed_to_idx: bool = True,
    range_lookup_name: str = "rng128",
    B=None,
):
    """Compile `n_items` complete **seed-derived sponge-leaf + binary Merkle path** openings into ONE
    power-of-two `G.PoseRegion` space (0 dynamic layout -> 100% static `circuit_root`!).

    Each item `s in [0, n_items)` occupies a contiguous power-of-two stride `S_ITEM = 1 << item_bits`
    rows inside `sp_p2` (indexed by `(s, r)`):
      - `r == 0`                                   : seed PRG `Poseidon2(Public(spot_seed), s + offset, ..., TAG_DRAW)`
      - `r == 1 .. n_sponge_blocks`                : sponge absorb of `msg_words[s, r-1, 0..7]`
      - `r == 1 + n_sponge_blocks .. +tree_depth`  : depth-`tree_depth` Merkle path to `Public(root_0..3)`!

    Returns `(sp_p2, pose_region, msg_cols[0..7])` where `msg_cols[j]` (on `sp_p2`) holds the absorbed
    message words at `r in [1, n_sponge_blocks]`, ready to be bound to `w_tiles` / `x_rows`!
    """
    rows_per_item = 1 + n_sponge_blocks + tree_depth
    r_bits = max(2, (rows_per_item - 1).bit_length())
    s_bits = max(1, (n_items - 1).bit_length())
    # Ensure at least 32 spare blinding rows on sp_p2 without 2x doubling when large
    while ((1 << s_bits) - n_items) * (1 << r_bits) < 32:
        s_bits += 1
    n_content = n_items * (1 << r_bits)
    sp = ctx.space(name, [("s", s_bits), ("r", r_bits)], padded=False, content=n_content)
    stride = 1 << r_bits

    # 1. Build exact witness arrays on sp_p2 (batched across all n_items -> fast on GPU & C++ CPU!)
    Bk = _p2_backend(B)
    inputs = np.zeros((12, n_content), dtype=np.uint64)
    msg_arr = np.zeros((WORDS_PER_PERM, n_content), dtype=np.uint64)
    sib_arr = np.zeros((4, n_content), dtype=np.uint64)
    dir_arr = np.zeros(n_content, dtype=np.uint8)
    seed_lo_arr = np.zeros(n_content, dtype=np.uint64)
    seed_hi_arr = np.zeros(n_content, dtype=np.uint64)
    idx_acc_arr = np.zeros(n_content, dtype=np.uint64)

    m0 = 1 + n_sponge_blocks
    m_last = m0 + tree_depth - 1
    item_bases = np.arange(n_items, dtype=np.int64) * stride

    # Row r == 0: batched seed draws for all s in [0, n_items)
    st_seed = np.zeros((12, n_items), dtype=np.uint64)
    ss4 = np.asarray(spot_seed_vals, dtype=np.uint64) % np.uint64(P)
    st_seed[:4, :] = ss4[:, None]
    st_seed[4, :] = (np.arange(n_items, dtype=np.uint64) + np.uint64(draw_idx_offset)) % np.uint64(P)
    st_seed[10, :] = np.uint64(domain_draw % P)
    st_seed[11, :] = np.uint64(TAG_DRAW)
    inputs[:, item_bases] = st_seed
    w0_all = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st_seed), Bk, trace=False)), dtype=np.uint64)[0, :] if ctx.prove else np.zeros(n_items, dtype=np.uint64)
    if fixed_top_bits is None and fixed_top_dir is not None:
        fixed_top_bits = (int(fixed_top_dir) & 1,)
    seed_bits = tree_depth - len(fixed_top_bits) if fixed_top_bits is not None else tree_depth
    assert 1 <= seed_bits <= 28 if mod_n is not None else 1 <= seed_bits <= 30
    if mod_n is None:
        mask_d = np.uint64((1 << seed_bits) - 1)
        seed_lo_arr[item_bases] = w0_all & mask_d
        seed_hi_arr[item_bases] = w0_all >> np.uint64(seed_bits)
    else:
        if isinstance(mod_n, np.ndarray):
            mn_arr = np.asarray(mod_n, dtype=np.int64).reshape(-1)
            if len(mn_arr) != n_items or int(mn_arr.min()) < 1 or int(mn_arr.max()) > (1 << seed_bits):
                raise ValueError(f"per-item mod_n out of [1, {1 << seed_bits}]")
            n_u64 = mn_arr.astype(np.uint64)
        else:
            if not (1 <= int(mod_n) <= (1 << seed_bits)):
                raise ValueError(f"mod_n={mod_n} must lie in [1, {1 << seed_bits}]")
            n_u64 = np.uint64(int(mod_n))
        seed_lo_arr[item_bases] = w0_all % n_u64
        seed_hi_arr[item_bases] = w0_all // n_u64

    # Rows r == 1 .. n_sponge_blocks: batched sponge absorb across all n_items
    st_sp = np.zeros((12, n_items), dtype=np.uint64)
    st_sp[10, :] = np.uint64(domain_sponge % P)
    st_sp[11, :] = np.uint64(TAG_SPONGE)
    msg_u64 = np.asarray(msg_words_3d, dtype=np.uint64) % np.uint64(P)
    for b in range(n_sponge_blocks):
        rows_b = item_bases + (1 + b)
        blk = np.ascontiguousarray(msg_u64[:, b, :].T, dtype=np.uint64)  # (8, n_items)
        msg_arr[:, rows_b] = blk
        for j in range(WORDS_PER_PERM):
            st_sp[j] = ((st_sp[j].astype(object) + blk[j].astype(object)) % P).astype(np.uint64)
        inputs[:, rows_b] = st_sp
        if ctx.prove:
            st_sp = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st_sp), Bk, trace=False)), dtype=np.uint64)
    cur_node = st_sp[:4, :].copy()  # (4, n_items)

    # Rows r == m0 .. m_last: batched Merkle path across all n_items
    acc_idx = np.zeros(n_items, dtype=np.uint64)
    dirs_u8 = np.asarray(dir_bits_2d, dtype=np.uint8) & np.uint8(1)
    sibs_u64 = np.asarray(siblings_3d, dtype=np.uint64) % np.uint64(P)
    for d in range(tree_depth):
        rows_d = item_bases + (m0 + d)
        db = dirs_u8[:, d]
        dir_arr[rows_d] = db
        acc_idx = acc_idx + (db.astype(np.uint64) << np.uint64(d))
        idx_acc_arr[rows_d] = acc_idx
        sib_d = sibs_u64[:, d, :].T  # (4, n_items)
        sib_arr[:, rows_d] = sib_d
        st_m = np.zeros((12, n_items), dtype=np.uint64)
        is_r = (db == 1)[None, :]
        st_m[0:4, :] = np.where(is_r, sib_d, cur_node)
        st_m[4:8, :] = np.where(is_r, cur_node, sib_d)
        st_m[11, :] = np.uint64(TAG_NODE)
        inputs[:, rows_d] = st_m
        if ctx.prove:
            cur_node = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st_m), Bk, trace=False)), dtype=np.uint64)[:4, :]

    # 2. Instantiate full Plonky3 Goldilocks Poseidon2 permutation region (all 30 rounds constrained!)
    pose = G.PoseRegion(sp, inputs=inputs if ctx.prove else None, B=Bk)
    c_msg = [sp.col(f"msg{j}", msg_arr[j], phase=1) for j in range(WORDS_PER_PERM)]
    c_sib = [sp.col(f"sib{j}", sib_arr[j], phase=1) for j in range(4)]
    c_dir = sp.col("dir", dir_arr, phase=1)
    c_slo = sp.col("seed_lo", seed_lo_arr, phase=1)
    c_shi = sp.col("seed_hi", seed_hi_arr, phase=1)
    c_iacc = sp.col("idx_acc", idx_acc_arr, phase=1)

    # Booleanity of dir_bits
    sp.zero(c_dir.ex * (c_dir.ex - Z.Ex.const(1)), tag=f"{name}.dir_bool")

    # 3. Seed row constraints (r == 0): bind inputs to Public(spot_seed_0..3) and exact s + draw_idx_offset!
    ind_r0 = sp.ind(r=0)
    ex_s_idx = Z.Ex.atom(Z.IndexP(sp.vars("s"), 1))
    for j in range(4):
        sp.zero(ind_r0 * (pose.I(j).ex - Z.Ex.atom(spot_seed_pub_atoms[j])), tag=f"{name}.seed.in{j}")
    sp.zero(ind_r0 * (pose.I(4).ex - (ex_s_idx + Z.Ex.const(draw_idx_offset % P))), tag=f"{name}.seed.sidx")
    for j in range(5, 10):
        sp.zero(ind_r0 * pose.I(j).ex, tag=f"{name}.seed.z{j}")
    sp.zero(ind_r0 * (pose.I(10).ex - Z.Ex.const(domain_draw % P)), tag=f"{name}.seed.dom")
    sp.zero(ind_r0 * (pose.I(11).ex - Z.Ex.const(TAG_DRAW)), tag=f"{name}.seed.tag")
    # Exact canonical Goldilocks `< P` split of O_0 (accepts EVERY O_0 in [0, P - 1] incl. P - 1; rejects >= P!)
    c_mod_n = add_canonical_goldilocks_split(
        ctx, sp, name=name, ind_r0=ind_r0, val_ex=pose.O(0).ex,
        w0_all=w0_all, item_bases=item_bases, n_content=n_content,
        c_slo=c_slo, c_shi=c_shi, seed_lo_arr=seed_lo_arr, seed_hi_arr=seed_hi_arr,
        seed_bits=seed_bits, mod_n=mod_n, range_lookup_name=range_lookup_name,
    )
    sp._c_mod_n = c_mod_n

    # 4. Sponge rows: r == 1 (init) and r in [2, n_sponge_blocks] (chained absorb from previous row r-1!)
    ind_r1 = sp.ind(r=1)
    for j in range(WORDS_PER_PERM):
        sp.zero(ind_r1 * (pose.I(j).ex - c_msg[j].ex), tag=f"{name}.sp0.m{j}")
    for j in range(8, 10):
        sp.zero(ind_r1 * pose.I(j).ex, tag=f"{name}.sp0.z{j}")
    sp.zero(ind_r1 * (pose.I(10).ex - Z.Ex.const(domain_sponge % P)), tag=f"{name}.sp0.dom")
    sp.zero(ind_r1 * (pose.I(11).ex - Z.Ex.const(TAG_SPONGE)), tag=f"{name}.sp0.tag")

    if n_sponge_blocks > 1:
        # On row r in [1, n_sponge_blocks - 1], next row (shift=+1) absorbs msg[r+1] into O[r]!
        sel_sp_step = sp.lt("r", n_sponge_blocks) - ind_r0
        for j in range(WORDS_PER_PERM):
            i_nxt = pose.I(j).on(sp, shift=1)
            m_nxt = c_msg[j].on(sp, shift=1)
            sp.zero(sel_sp_step * (i_nxt - (pose.O(j).ex + m_nxt)), tag=f"{name}.sp.chain{j}")
        for j in range(8, 12):
            i_nxt = pose.I(j).on(sp, shift=1)
            sp.zero(sel_sp_step * (i_nxt - pose.O(j).ex), tag=f"{name}.sp.cap{j}")

    # 5. Merkle path rows: r == m0 .. m_last (previous row r-1 outputs cur_node for EVERY d = 0..D-1!!)
    #    Notice the magic: at r = m0 - 1 (= n_sponge_blocks), pose.O(0..3) IS the sponge leaf!
    #    At r = m0 + d - 1 (d >= 1), pose.O(0..3) IS the parent digest from level d-1!
    #    So ONE unified shift=+1 constraint over r in [m0 - 1, m_last - 1] wires ALL D Merkle levels!!
    sel_mk_step = sp.lt("r", m_last) - sp.lt("r", m0 - 1)
    d_nxt = c_dir.on(sp, shift=1)
    for j in range(4):
        cur_j = pose.O(j).ex
        sib_nxt = c_sib[j].on(sp, shift=1)
        i_left_nxt = pose.I(j).on(sp, shift=1)
        i_right_nxt = pose.I(4 + j).on(sp, shift=1)
        sp.zero(sel_mk_step * (i_left_nxt - ((Z.Ex.const(1) - d_nxt) * cur_j + d_nxt * sib_nxt)),
                tag=f"{name}.mk.L{j}")
        sp.zero(sel_mk_step * (i_right_nxt - (d_nxt * cur_j + (Z.Ex.const(1) - d_nxt) * sib_nxt)),
                tag=f"{name}.mk.R{j}")
    for j in range(8, 11):
        sp.zero(sel_mk_step * pose.I(j).on(sp, shift=1), tag=f"{name}.mk.z{j}")
    sp.zero(sel_mk_step * (pose.I(11).on(sp, shift=1) - Z.Ex.const(TAG_NODE)), tag=f"{name}.mk.tag")

    # Root equality at r == m_last: pose.O(0..3) == Public(root_0..3)!!
    ind_mlast = sp.ind(r=m_last)
    for j in range(4):
        sp.zero(ind_mlast * (pose.O(j).ex - Z.Ex.atom(root_pub_atoms[j])), tag=f"{name}.mk.root{j}")

    # 6. Bind Merkle direction bits `dir[0..D-1]` to seed-derived `seed_lo` at r == 0!
    #    Recompose leaf_idx along r = m0 .. m_last using running accumulator `idx_acc` (shift=+1):
    #      at r = m0: idx_acc == dir
    #      at r = m0 + d (d >= 1): idx_acc[r] == idx_acc[r-1] + 2^d * dir[r]  (via power-of-2 column!)
    pow2_arr = np.zeros(n_content, dtype=np.uint64)
    for s in range(n_items):
        for d in range(tree_depth):
            pow2_arr[s * stride + m0 + d] = np.uint64((1 << d) % P)
    c_p2 = sp.col("pow2", pow2_arr, phase=1)
    ind_m0 = sp.ind(r=m0)
    sp.zero(ind_m0 * (c_p2.ex - Z.Ex.const(1)), tag=f"{name}.p2.init")
    sp.zero(ind_m0 * (c_iacc.ex - c_dir.ex), tag=f"{name}.iacc.init")
    if tree_depth > 1:
        sel_idx_step = sp.lt("r", m_last) - sp.lt("r", m0)
        sp.zero(sel_idx_step * (c_p2.on(sp, shift=1) - Z.Ex.const(2) * c_p2.ex), tag=f"{name}.p2.step")
        sp.zero(
            sel_idx_step * (c_iacc.on(sp, shift=1) - (c_iacc.ex + c_p2.on(sp, shift=1) * c_dir.on(sp, shift=1))),
            tag=f"{name}.iacc.step",
        )
    # Link final recomposed `idx_acc` at r == m_last back to `seed_lo` (+ fixed top bit) at r == 0 via shift = m_last!
    top_offset = 0
    if fixed_top_bits is not None:
        for k_tb, tb in enumerate(fixed_top_bits):
            b_val = int(tb) & 1
            sp.zero(sp.ind(r=m_last - k_tb) * (c_dir.ex - Z.Ex.const(b_val)), tag=f"{name}.top_dir_fixed{k_tb}")
            top_offset |= b_val << (tree_depth - 1 - k_tb)
        expected_idx_ex = c_slo.ex + Z.Ex.const(top_offset % P)
    else:
        expected_idx_ex = c_slo.ex
    if link_seed_to_idx:
        sp.zero(ind_r0 * (c_iacc.on(sp, shift=m_last) - expected_idx_ex), tag=f"{name}.seed_eq_leaf_idx")
    sp._c_iacc = c_iacc
    sp._m_last = m_last
    sp._top_offset = top_offset

    # 7. Exact zero-off-active-rows (`zoff`) constraints so NO inactive row can be perturbed freely!
    sel_sp_all = sp.lt("r", m0) - ind_r0
    sel_not_sp = sp.sel() - sel_sp_all
    for j in range(WORDS_PER_PERM):
        sp.zero(sel_not_sp * c_msg[j].ex, tag=f"{name}.msg{j}.zoff")
    sel_mk_all = (sp.lt("r", m_last + 1) if m_last + 1 < stride else sp.sel()) - sp.lt("r", m0)
    sel_not_mk = sp.sel() - sel_mk_all
    sp.zero(sel_not_mk * c_dir.ex, tag=f"{name}.dir.zoff")
    sp.zero(sel_not_mk * c_p2.ex, tag=f"{name}.pow2.zoff")
    sp.zero(sel_not_mk * c_iacc.ex, tag=f"{name}.iacc.zoff")
    for j in range(4):
        sp.zero(sel_not_mk * c_sib[j].ex, tag=f"{name}.sib{j}.zoff")
    if m_last + 1 < stride:
        sel_unused = sp.sel() - sp.lt("r", m_last + 1)
        for j in range(12):
            sp.zero(sel_unused * pose.I(j).ex, tag=f"{name}.unused.I{j}")

    return sp, pose, c_msg, c_dir, c_slo


def add_indexed_merkle_openings_region(
    ctx: G.Ctx,
    name: str,
    *,
    n_items: int,
    tree_depth: int,
    root_pub_atoms: list[R2.PublicAtom],
    active_pub_atom: R2.PublicAtom,
    leaf_vals_1d: np.ndarray,      # shape (n_items,) uint64 -> leaf digest is [leaf_val, 0, 0, 0]
    siblings_3d: np.ndarray,       # shape (n_items, tree_depth, 4) uint64
    dir_bits_2d: np.ndarray,       # shape (n_items, tree_depth) uint8 (binary decomp of leaf_idx)
    item_active_1d: np.ndarray | None = None,
    min_s_bits: int = 1,
    B=None,
):
    """Compile `n_items` depth-`tree_depth` binary Merkle openings of `[leaf_val, 0, 0, 0]` to
    `Public(root_0..3)` (gated by `Public(active_pub_atom)` so unconstrained mode passes with 0 root).

    Each item `g in [0, n_items)` occupies `stride = 1 << r_bits` rows (`r = 0 .. tree_depth - 1`):
      - `r == 0`: `cur = [leaf_val[g], 0, 0, 0]`, `idx_acc = dir[0]`;
      - `r == d`: `cur = prev_O[0..3]`, `idx_acc = prev_idx_acc + 2^d * dir[d]`;
      - `r == tree_depth - 1`: `active * (pose.O(0..3) - Public(root_0..3)) == 0`.
    Returns `(sp, c_leaf_val, c_iacc, m_last)` where `c_leaf_val` at `r=0` and `c_iacc` at `r=m_last`
    are ready to be linked to `sp_gen` (`gen_dfa_allowed` and `gen_tok`)!
    """
    r_bits = max(2, (tree_depth - 1).bit_length())
    s_bits = max(int(min_s_bits), (n_items - 1).bit_length())
    while ((1 << s_bits) - n_items) * (1 << r_bits) < 32:
        s_bits += 1
    n_content = n_items * (1 << r_bits)
    sp = ctx.space(name, [("s", s_bits), ("r", r_bits)], padded=False, content=n_content)
    stride = 1 << r_bits
    m_last = tree_depth - 1
    Bk = _p2_backend(B)

    inputs = np.zeros((12, n_content), dtype=np.uint64)
    sib_arr = np.zeros((4, n_content), dtype=np.uint64)
    dir_arr = np.zeros(n_content, dtype=np.uint8)
    lval_arr = np.zeros(n_content, dtype=np.uint64)
    idx_acc_arr = np.zeros(n_content, dtype=np.uint64)
    pow2_arr = np.zeros(n_content, dtype=np.uint64)

    item_bases = np.arange(n_items, dtype=np.int64) * stride
    lv_u64 = np.asarray(leaf_vals_1d, dtype=np.uint64) % np.uint64(P)
    lval_arr[item_bases] = lv_u64
    cur_node = np.zeros((4, n_items), dtype=np.uint64)
    cur_node[0, :] = lv_u64

    dirs_u8 = np.asarray(dir_bits_2d, dtype=np.uint8) & np.uint8(1)
    sibs_u64 = np.asarray(siblings_3d, dtype=np.uint64) % np.uint64(P)
    acc_idx = np.zeros(n_items, dtype=np.uint64)
    for d in range(tree_depth):
        rows_d = item_bases + d
        db = dirs_u8[:, d]
        dir_arr[rows_d] = db
        pow2_arr[rows_d] = np.uint64((1 << d) % P)
        acc_idx = acc_idx + (db.astype(np.uint64) << np.uint64(d))
        idx_acc_arr[rows_d] = acc_idx
        sib_d = sibs_u64[:, d, :].T
        sib_arr[:, rows_d] = sib_d
        st_m = np.zeros((12, n_items), dtype=np.uint64)
        is_r = (db == 1)[None, :]
        st_m[0:4, :] = np.where(is_r, sib_d, cur_node)
        st_m[4:8, :] = np.where(is_r, cur_node, sib_d)
        st_m[11, :] = np.uint64(TAG_NODE)
        inputs[:, rows_d] = st_m
        if ctx.prove:
            cur_node = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st_m), Bk, trace=False)), dtype=np.uint64)[:4, :]

    pose = G.PoseRegion(sp, inputs=inputs if ctx.prove else None, B=Bk)
    c_sib = [sp.col(f"sib{j}", sib_arr[j], phase=1) for j in range(4)]
    c_dir = sp.col("dir", dir_arr, phase=1)
    c_lval = sp.col("lval", lval_arr, phase=1)
    c_iacc = sp.col("idx_acc", idx_acc_arr, phase=1)
    c_p2 = sp.col("pow2", pow2_arr, phase=1)

    sp.zero(c_dir.ex * (c_dir.ex - Z.Ex.const(1)), tag=f"{name}.dir_bool")
    ind_r0 = sp.ind(r=0)
    # Row r == 0 wires cur = [lval, 0, 0, 0]
    sp.zero(ind_r0 * (pose.I(0).ex - ((Z.Ex.const(1) - c_dir.ex) * c_lval.ex + c_dir.ex * c_sib[0].ex)), tag=f"{name}.r0.L0")
    sp.zero(ind_r0 * (pose.I(4).ex - (c_dir.ex * c_lval.ex + (Z.Ex.const(1) - c_dir.ex) * c_sib[0].ex)), tag=f"{name}.r0.R0")
    for j in range(1, 4):
        sp.zero(ind_r0 * (pose.I(j).ex - c_dir.ex * c_sib[j].ex), tag=f"{name}.r0.L{j}")
        sp.zero(ind_r0 * (pose.I(4 + j).ex - (Z.Ex.const(1) - c_dir.ex) * c_sib[j].ex), tag=f"{name}.r0.R{j}")
    for j in range(8, 11):
        sp.zero(ind_r0 * pose.I(j).ex, tag=f"{name}.r0.z{j}")
    sp.zero(ind_r0 * (pose.I(11).ex - Z.Ex.const(TAG_NODE)), tag=f"{name}.r0.tag")
    sp.zero(ind_r0 * (c_p2.ex - Z.Ex.const(1)), tag=f"{name}.p2.init")
    sp.zero(ind_r0 * (c_iacc.ex - c_dir.ex), tag=f"{name}.iacc.init")

    if tree_depth > 1:
        sel_step = sp.lt("r", m_last)
        d_nxt = c_dir.on(sp, shift=1)
        for j in range(4):
            cur_j = pose.O(j).ex
            sib_nxt = c_sib[j].on(sp, shift=1)
            sp.zero(sel_step * (pose.I(j).on(sp, shift=1) - ((Z.Ex.const(1) - d_nxt) * cur_j + d_nxt * sib_nxt)),
                    tag=f"{name}.mk.L{j}")
            sp.zero(sel_step * (pose.I(4 + j).on(sp, shift=1) - (d_nxt * cur_j + (Z.Ex.const(1) - d_nxt) * sib_nxt)),
                    tag=f"{name}.mk.R{j}")
        for j in range(8, 11):
            sp.zero(sel_step * pose.I(j).on(sp, shift=1), tag=f"{name}.mk.z{j}")
        sp.zero(sel_step * (pose.I(11).on(sp, shift=1) - Z.Ex.const(TAG_NODE)), tag=f"{name}.mk.tag")
        sp.zero(sel_step * (c_p2.on(sp, shift=1) - Z.Ex.const(2) * c_p2.ex), tag=f"{name}.p2.step")
        sp.zero(
            sel_step * (c_iacc.on(sp, shift=1) - (c_iacc.ex + c_p2.on(sp, shift=1) * d_nxt)),
            tag=f"{name}.iacc.step",
        )

    ind_mlast = sp.ind(r=m_last)
    ex_act = Z.Ex.atom(active_pub_atom)
    if item_active_1d is not None:
        iact_arr = np.zeros(n_content, dtype=np.uint8)
        ia_u8 = (np.asarray(item_active_1d, dtype=np.uint8) & np.uint8(1)).reshape(n_items)
        iact_arr[item_bases + m_last] = ia_u8
        c_iact = sp.col("item_act", iact_arr, phase=1)
        sp.zero(c_iact.ex * (c_iact.ex - Z.Ex.const(1)), tag=f"{name}.iact_bool")
        sp.zero((sp.sel() - ind_mlast) * c_iact.ex, tag=f"{name}.iact.zoff")
        for j in range(4):
            sp.zero(ind_mlast * ex_act * c_iact.ex * (pose.O(j).ex - Z.Ex.atom(root_pub_atoms[j])), tag=f"{name}.mk.root{j}")
        sp._c_item_act = c_iact
    else:
        for j in range(4):
            sp.zero(ind_mlast * ex_act * (pose.O(j).ex - Z.Ex.atom(root_pub_atoms[j])), tag=f"{name}.mk.root{j}")
        sp._c_item_act = None

    # Exact zero-off-active-rows (`zoff`) constraints
    sp.zero((sp.sel() - ind_r0) * c_lval.ex, tag=f"{name}.lval.zoff")
    if tree_depth < stride:
        sel_unused = sp.sel() - sp.lt("r", tree_depth)
        sp.zero(sel_unused * c_dir.ex, tag=f"{name}.dir.zoff")
        sp.zero(sel_unused * c_p2.ex, tag=f"{name}.pow2.zoff")
        sp.zero(sel_unused * c_iacc.ex, tag=f"{name}.iacc.zoff")
        for j in range(4):
            sp.zero(sel_unused * c_sib[j].ex, tag=f"{name}.sib{j}.zoff")
        for j in range(12):
            sp.zero(sel_unused * pose.I(j).ex, tag=f"{name}.unused.I{j}")
    return sp, c_lval, c_iacc, m_last


def add_sponge_merkle_openings_region(
    ctx: G.Ctx,
    name: str,
    *,
    n_items: int,
    n_sponge_blocks: int,
    tree_depth: int,
    root_pub_atoms: list[R2.PublicAtom],
    msg_words_3d: np.ndarray,      # shape (n_items, n_sponge_blocks, 8) uint64
    siblings_3d: np.ndarray,       # shape (n_items, tree_depth, 4) uint64
    dir_bits_2d: np.ndarray,       # shape (n_items, tree_depth) uint8
    domain_sponge: int = 1,
    active_ex=None,
    fixed_top_bits: tuple[int, ...] | None = None,
    min_s_bits: int = 1,
    B=None,
):
    """Compile `n_items` sponge-leaf + binary Merkle path openings to `Public(root_0..3)` with
    exact `zoff` constraints on every inactive row."""
    rows_per_item = n_sponge_blocks + tree_depth
    r_bits = max(2, (rows_per_item - 1).bit_length())
    s_bits = max(int(min_s_bits), (n_items - 1).bit_length())
    while ((1 << s_bits) - n_items) * (1 << r_bits) < 32:
        s_bits += 1
    n_content = n_items * (1 << r_bits)
    sp = ctx.space(name, [("s", s_bits), ("r", r_bits)], padded=False, content=n_content)
    stride = 1 << r_bits
    m0 = n_sponge_blocks
    m_last = m0 + tree_depth - 1
    Bk = _p2_backend(B)

    inputs = np.zeros((12, n_content), dtype=np.uint64)
    msg_arr = np.zeros((WORDS_PER_PERM, n_content), dtype=np.uint64)
    sib_arr = np.zeros((4, n_content), dtype=np.uint64)
    dir_arr = np.zeros(n_content, dtype=np.uint8)
    iacc_arr = np.zeros(n_content, dtype=np.uint64)
    p2_arr = np.zeros(n_content, dtype=np.uint64)
    bases = np.arange(n_items, dtype=np.int64) * stride

    st_sp = np.zeros((12, n_items), dtype=np.uint64)
    st_sp[10, :] = np.uint64(domain_sponge % P)
    st_sp[11, :] = np.uint64(TAG_SPONGE)
    msg_u64 = np.asarray(msg_words_3d, dtype=np.uint64) % np.uint64(P)
    for b in range(n_sponge_blocks):
        rows_b = bases + b
        blk = np.ascontiguousarray(msg_u64[:, b, :].T, dtype=np.uint64)
        msg_arr[:, rows_b] = blk
        st_sp[:WORDS_PER_PERM] = CPU.add(st_sp[:WORDS_PER_PERM], blk)
        inputs[:, rows_b] = st_sp
        if ctx.prove:
            st_sp = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st_sp), Bk, trace=False)), dtype=np.uint64)
    cur = st_sp[:4, :].copy()

    acc_i = np.zeros(n_items, dtype=np.uint64)
    dirs_u8 = np.asarray(dir_bits_2d, dtype=np.uint8) & np.uint8(1)
    sibs_u64 = np.asarray(siblings_3d, dtype=np.uint64) % np.uint64(P)
    for d in range(tree_depth):
        rows_d = bases + (m0 + d)
        db = dirs_u8[:, d]
        dir_arr[rows_d] = db
        p2_arr[rows_d] = np.uint64((1 << d) % P)
        acc_i = acc_i + (db.astype(np.uint64) << np.uint64(d))
        iacc_arr[rows_d] = acc_i
        sib_d = sibs_u64[:, d, :].T
        sib_arr[:, rows_d] = sib_d
        st_m = np.zeros((12, n_items), dtype=np.uint64)
        is_r = (db == 1)[None, :]
        st_m[0:4, :] = np.where(is_r, sib_d, cur)
        st_m[4:8, :] = np.where(is_r, cur, sib_d)
        st_m[11, :] = np.uint64(TAG_NODE)
        inputs[:, rows_d] = st_m
        if ctx.prove:
            cur = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st_m), Bk, trace=False)), dtype=np.uint64)[:4, :]

    pose = G.PoseRegion(sp, inputs=inputs if ctx.prove else None, B=Bk)
    c_msg = [sp.col(f"msg{j}", msg_arr[j], phase=1) for j in range(WORDS_PER_PERM)]
    c_sib = [sp.col(f"sib{j}", sib_arr[j], phase=1) for j in range(4)]
    c_dir = sp.col("dir", dir_arr, phase=1)
    c_iacc = sp.col("idx_acc", iacc_arr, phase=1)
    c_p2 = sp.col("pow2", p2_arr, phase=1)
    sp.zero(c_dir.ex * (c_dir.ex - Z.Ex.const(1)), tag=f"{name}.dir_bool")

    ind_r0 = sp.ind(r=0)
    for j in range(WORDS_PER_PERM):
        sp.zero(ind_r0 * (pose.I(j).ex - c_msg[j].ex), tag=f"{name}.sp0.m{j}")
    for j in range(8, 10):
        sp.zero(ind_r0 * pose.I(j).ex, tag=f"{name}.sp0.z{j}")
    sp.zero(ind_r0 * (pose.I(10).ex - Z.Ex.const(domain_sponge % P)), tag=f"{name}.sp0.dom")
    sp.zero(ind_r0 * (pose.I(11).ex - Z.Ex.const(TAG_SPONGE)), tag=f"{name}.sp0.tag")
    if n_sponge_blocks > 1:
        sel_sp_step = sp.lt("r", n_sponge_blocks - 1)
        for j in range(WORDS_PER_PERM):
            sp.zero(sel_sp_step * (pose.I(j).on(sp, shift=1) - (pose.O(j).ex + c_msg[j].on(sp, shift=1))),
                    tag=f"{name}.sp.chain{j}")
        for j in range(8, 12):
            sp.zero(sel_sp_step * (pose.I(j).on(sp, shift=1) - pose.O(j).ex), tag=f"{name}.sp.cap{j}")

    sel_mk_step = sp.lt("r", m_last) - sp.lt("r", m0 - 1)
    d_nxt = c_dir.on(sp, shift=1)
    for j in range(4):
        cur_j = pose.O(j).ex
        sib_nxt = c_sib[j].on(sp, shift=1)
        sp.zero(sel_mk_step * (pose.I(j).on(sp, shift=1) - ((Z.Ex.const(1) - d_nxt) * cur_j + d_nxt * sib_nxt)),
                tag=f"{name}.mk.L{j}")
        sp.zero(sel_mk_step * (pose.I(4 + j).on(sp, shift=1) - (d_nxt * cur_j + (Z.Ex.const(1) - d_nxt) * sib_nxt)),
                tag=f"{name}.mk.R{j}")
    for j in range(8, 11):
        sp.zero(sel_mk_step * pose.I(j).on(sp, shift=1), tag=f"{name}.mk.z{j}")
    sp.zero(sel_mk_step * (pose.I(11).on(sp, shift=1) - Z.Ex.const(TAG_NODE)), tag=f"{name}.mk.tag")

    ind_mlast = sp.ind(r=m_last)
    gate = ind_mlast if active_ex is None else (ind_mlast * active_ex)
    for j in range(4):
        sp.zero(gate * (pose.O(j).ex - Z.Ex.atom(root_pub_atoms[j])), tag=f"{name}.mk.root{j}")
    if fixed_top_bits is not None:
        for k_tb, tb in enumerate(fixed_top_bits):
            b_val = int(tb) & 1
            sp.zero(sp.ind(r=m_last - k_tb) * (c_dir.ex - Z.Ex.const(b_val)), tag=f"{name}.top_dir_fixed{k_tb}")

    ind_m0 = sp.ind(r=m0)
    sp.zero(ind_m0 * (c_p2.ex - Z.Ex.const(1)), tag=f"{name}.p2.init")
    sp.zero(ind_m0 * (c_iacc.ex - c_dir.ex), tag=f"{name}.iacc.init")
    if tree_depth > 1:
        sel_idx_step = sp.lt("r", m_last) - sp.lt("r", m0)
        sp.zero(sel_idx_step * (c_p2.on(sp, shift=1) - Z.Ex.const(2) * c_p2.ex), tag=f"{name}.p2.step")
        sp.zero(
            sel_idx_step * (c_iacc.on(sp, shift=1) - (c_iacc.ex + c_p2.on(sp, shift=1) * c_dir.on(sp, shift=1))),
            tag=f"{name}.iacc.step",
        )

    # Exact zero-off-active-rows (`zoff`) constraints
    sel_not_sp = sp.sel() - sp.lt("r", m0)
    for j in range(WORDS_PER_PERM):
        sp.zero(sel_not_sp * c_msg[j].ex, tag=f"{name}.msg{j}.zoff")
    sel_mk_all = (sp.lt("r", m_last + 1) if m_last + 1 < stride else sp.sel()) - sp.lt("r", m0)
    sel_not_mk = sp.sel() - sel_mk_all
    sp.zero(sel_not_mk * c_dir.ex, tag=f"{name}.dir.zoff")
    sp.zero(sel_not_mk * c_p2.ex, tag=f"{name}.pow2.zoff")
    sp.zero(sel_not_mk * c_iacc.ex, tag=f"{name}.iacc.zoff")
    for j in range(4):
        sp.zero(sel_not_mk * c_sib[j].ex, tag=f"{name}.sib{j}.zoff")
    if m_last + 1 < stride:
        sel_unused = sp.sel() - sp.lt("r", m_last + 1)
        for j in range(12):
            sp.zero(sel_unused * pose.I(j).ex, tag=f"{name}.unused.I{j}")

    return sp, pose, c_msg, c_dir, c_iacc, m_last


def add_fixed_sponge_region(
    ctx: G.Ctx,
    name: str,
    *,
    n_items: int,
    n_sponge_blocks: int,
    msg_words_3d: np.ndarray,      # shape (n_items, n_sponge_blocks, 8) uint64
    domain_sponge: int = 4,
    cap_init_4_2d: np.ndarray | None = None,
    out_pub_atoms: list[R2.PublicAtom] | None = None,
    B=None,
):
    """Compile `n_items` fixed-length Poseidon2 sponge evaluations (unkeyed or keyed PRF) with exact `zoff`."""
    r_bits = max(2, (n_sponge_blocks - 1).bit_length()) if n_sponge_blocks > 1 else 2
    s_bits = max(1, (n_items - 1).bit_length())
    while ((1 << s_bits) - n_items) * (1 << r_bits) < 32:
        s_bits += 1
    n_content = n_items * (1 << r_bits)
    sp = ctx.space(name, [("s", s_bits), ("r", r_bits)], padded=False, content=n_content)
    stride = 1 << r_bits
    last_r = n_sponge_blocks - 1
    Bk = _p2_backend(B)

    inputs = np.zeros((12, n_content), dtype=np.uint64)
    msg_arr = np.zeros((WORDS_PER_PERM, n_content), dtype=np.uint64)
    key_arr = np.zeros((4, n_content), dtype=np.uint64) if cap_init_4_2d is not None else None
    bases = np.arange(n_items, dtype=np.int64) * stride

    st = np.zeros((12, n_items), dtype=np.uint64)
    if cap_init_4_2d is not None:
        k_u64 = np.asarray(cap_init_4_2d, dtype=np.uint64).reshape(n_items, 4) % np.uint64(P)
        st[8:12, :] = k_u64.T
        key_arr[:, bases] = k_u64.T
    else:
        st[10, :] = np.uint64(domain_sponge % P)
        st[11, :] = np.uint64(TAG_SPONGE)

    msg_u64 = np.asarray(msg_words_3d, dtype=np.uint64) % np.uint64(P)
    for b in range(n_sponge_blocks):
        rows_b = bases + b
        blk = np.ascontiguousarray(msg_u64[:, b, :].T, dtype=np.uint64)
        msg_arr[:, rows_b] = blk
        st[:WORDS_PER_PERM] = CPU.add(st[:WORDS_PER_PERM], blk)
        inputs[:, rows_b] = st
        if ctx.prove:
            st = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st), Bk, trace=False)), dtype=np.uint64)

    pose = G.PoseRegion(sp, inputs=inputs if ctx.prove else None, B=Bk)
    c_msg = [sp.col(f"msg{j}", msg_arr[j], phase=1) for j in range(WORDS_PER_PERM)]
    c_key = [sp.col(f"key{j}", key_arr[j], phase=1) for j in range(4)] if key_arr is not None else None

    ind_r0 = sp.ind(r=0)
    for j in range(WORDS_PER_PERM):
        sp.zero(ind_r0 * (pose.I(j).ex - c_msg[j].ex), tag=f"{name}.sp0.m{j}")
    if c_key is not None:
        for j in range(4):
            sp.zero(ind_r0 * (pose.I(8 + j).ex - c_key[j].ex), tag=f"{name}.sp0.k{j}")
            sp.zero((sp.sel() - ind_r0) * c_key[j].ex, tag=f"{name}.key{j}.zoff")
    else:
        for j in range(8, 10):
            sp.zero(ind_r0 * pose.I(j).ex, tag=f"{name}.sp0.z{j}")
        sp.zero(ind_r0 * (pose.I(10).ex - Z.Ex.const(domain_sponge % P)), tag=f"{name}.sp0.dom")
        sp.zero(ind_r0 * (pose.I(11).ex - Z.Ex.const(TAG_SPONGE)), tag=f"{name}.sp0.tag")

    if n_sponge_blocks > 1:
        sel_step = sp.lt("r", n_sponge_blocks - 1)
        for j in range(WORDS_PER_PERM):
            sp.zero(sel_step * (pose.I(j).on(sp, shift=1) - (pose.O(j).ex + c_msg[j].on(sp, shift=1))),
                    tag=f"{name}.sp.chain{j}")
        for j in range(8, 12):
            sp.zero(sel_step * (pose.I(j).on(sp, shift=1) - pose.O(j).ex), tag=f"{name}.sp.cap{j}")

    if out_pub_atoms is not None:
        ind_last = sp.ind(r=last_r)
        for j in range(4):
            sp.zero(ind_last * (pose.O(j).ex - Z.Ex.atom(out_pub_atoms[j])), tag=f"{name}.out{j}")

    if n_sponge_blocks < stride:
        sel_unused = sp.sel() - sp.lt("r", n_sponge_blocks)
        for j in range(WORDS_PER_PERM):
            sp.zero(sel_unused * c_msg[j].ex, tag=f"{name}.msg{j}.zoff")
        for j in range(12):
            sp.zero(sel_unused * pose.I(j).ex, tag=f"{name}.unused.I{j}")

    return sp, pose, c_msg, c_key, last_r
