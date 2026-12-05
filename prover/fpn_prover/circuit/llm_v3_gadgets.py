# SPDX-License-Identifier: Apache-2.0
"""Reusable Algebraic, RLC-Binding, Positive-RMSNorm, Multi-Chunk GEMM, & Dyadic-Rescaling Gadgets
for the Welded Full-Checkpoint `LLM_INFERENCE_V2` (`v3.0`) Circuit (`llm_v3.py`).

Every helper in this module satisfies two strict invariants:
  1. **Zero `E_NONCANONICAL` views (`DESC_VERSION_V2 = 2`):** Every `Z.View` has `place.bits > 0`
     and at least one live cube variable (never fixing all variables to Boolean constants), and
     every Phase-1 / Phase-10 vector reserves `>= 32` blinding tail cells;
  2. **Zero modular wraparound & zero under-constrained columns:** Every division, inequality,
     sign-magnitude split, `rsqrt` enclosure, `exp14`/`sigmoid14` lookup, and dyadic rescaling
     is range-checked over `Z` strictly below `P / 2`, with `zoff` constraints zeroing every
     inactive padded row.
"""
from __future__ import annotations

import math
import numpy as np

from ..backend import poseidon2 as PS
from ..backend import relation2 as R2
from ..backend.field import CPU as _CPU, ONE, P, ZERO, hmul
from . import dsl as G
from . import dsl as Z
from . import poseidon2_merkle as P2M

LIMB_BITS = 7
LIMB_BASE = 1 << LIMB_BITS  # 128

N_LIMBS_U14 = 2             # 14 bits
N_LIMBS_U21 = 3             # 21 bits
N_LIMBS_U28 = 4             # 28 bits
N_LIMBS_U35 = 5             # 35 bits
N_LIMBS_U42 = 6             # 42 bits
N_LIMBS_U49 = 7             # 49 bits (< 63 bits Goldilocks half-modulus!)
N_LIMBS_U56 = 8             # 56 bits

EXP14_BITS = 12
EXP14_LEN = 4032            # 2^12 - 64 -> >= 64 tail rows for ZK blinding
EXP14_SCALE = 1 << 14       # 16,384
EXP29_SHIFT = 29
EXP29_SCALE = 1 << EXP29_SHIFT
EXP29_STEP = round(math.exp(-1.0 / 256.0) * EXP29_SCALE)
EXP29_TO_14_SHIFT = EXP29_SHIFT - 14
EXP29_TO_14_HALF = 1 << (EXP29_TO_14_SHIFT - 1)

RSQRT_DIV = 1 << 14         # 16,384
RSQRT_SCALE = 1 << 16       # 65,536
RSQRT_SCALE_SQ = RSQRT_SCALE * RSQRT_SCALE
NORM_FLOOR_FIXED = 64
RMS_SHIFT = 20
RMS_DIV = 1 << RMS_SHIFT    # 1,048,576
RMS_TOL_CAP = 1 << 26       # <= 64 integer units out of 8,192 (< 0.8%, covers BF16 + outlier quantization!)

# Precomputed Q29-verified `exp14` table
_EXP29_VALS = np.zeros(EXP14_LEN, dtype=np.int64)
_EXP29_REMS = np.zeros(EXP14_LEN, dtype=np.int64)
_EXP14_VALS = np.zeros(EXP14_LEN, dtype=np.int64)
_EXP14_REMS = np.zeros(EXP14_LEN, dtype=np.int64)


def _init_exp_tables():
    e = EXP29_SCALE
    for i in range(EXP14_LEN):
        _EXP29_VALS[i] = e
        q14 = (e + EXP29_TO_14_HALF) >> EXP29_TO_14_SHIFT
        r14 = (e + EXP29_TO_14_HALF) - (q14 << EXP29_TO_14_SHIFT)
        _EXP14_VALS[i] = q14
        _EXP14_REMS[i] = r14
        prod = e * EXP29_STEP + (1 << (EXP29_SHIFT - 1))
        nxt = prod >> EXP29_SHIFT
        rem = prod - (nxt << EXP29_SHIFT)
        if i + 1 < EXP14_LEN:
            _EXP29_REMS[i] = rem
        e = nxt


_init_exp_tables()
EXP14_TABLE = _EXP14_VALS.copy()


def exp14_eval(dx: int) -> int:
    if dx <= 0:
        return int(EXP14_TABLE[0])
    if dx >= EXP14_LEN:
        return 0
    return int(EXP14_TABLE[dx])


def safe_bits(n_items: int, min_bits: int = 6, min_spare: int = 32) -> int:
    b = max(min_bits, max(1, (n_items - 1).bit_length()))
    while (1 << b) - n_items < min_spare:
        b += 1
    return b


def safe_grid_s_bits(n_items: int, inner_size: int, min_spare: int = 32, min_s_bits: int = 1) -> int:
    b = max(int(min_s_bits), (n_items - 1).bit_length())
    while ((1 << b) - n_items) * inner_size < min_spare or (b + (inner_size - 1).bit_length()) < 6:
        b += 1
    return b


def decompose_limbs(vals: np.ndarray, n_limbs: int) -> list[np.ndarray]:
    v = np.asarray(vals, dtype=np.int64)
    if not Z.FORCE and v.size and (int(v.min()) < 0 or int(v.max()) >= (1 << (LIMB_BITS * n_limbs))):
        raise Z.ProofError(
            f"value out of [0, 2^{LIMB_BITS * n_limbs}): min={int(v.min())}, max={int(v.max())}"
        )
    v_u = np.where(v < 0, 0, v).astype(np.int64)
    return [((v_u >> (LIMB_BITS * k)) & (LIMB_BASE - 1)).astype(np.int64) for k in range(n_limbs)]


def recompose_ex(limb_cols: list) -> Z.Ex:
    acc = Z.Ex.const(0)
    for k, c in enumerate(limb_cols):
        acc = acc + Z.Ex.const((1 << (LIMB_BITS * k)) % P) * c.ex
    return acc


def range_check(cir: Z.Circuit, sp, tag: str, val_col, vals_np: np.ndarray, n_limbs: int):
    limbs = decompose_limbs(vals_np, n_limbs)
    lcols = []
    for k, lv in enumerate(limbs):
        lc = sp.col(f"{tag}.l{k}", lv, phase=1)
        cir.lookup("rng128", sp.nv, [lc.ex], sel=sp.sel(), vals=[lv],
                   sel_vals=np.ones(sp.content, dtype=np.int64))
        lcols.append(lc)
    sp.zero(val_col.ex - recompose_ex(lcols), tag=f"{tag}.recomp")
    return lcols


def range_check_exact_bits(cir: Z.Circuit, sp, tag: str, val_col, vals_np: np.ndarray, max_bits: int):
    n_limbs = (max_bits + LIMB_BITS - 1) // LIMB_BITS
    lcols = range_check(cir, sp, tag, val_col, vals_np, n_limbs)
    rem_bits = max_bits - LIMB_BITS * (n_limbs - 1)
    if rem_bits < LIMB_BITS:
        top_max = (1 << rem_bits) - 1
        top_v = (np.asarray(vals_np, dtype=np.int64) >> (LIMB_BITS * (n_limbs - 1))) & (LIMB_BASE - 1)
        top_sl = np.maximum(0, top_max - top_v) if Z.FORCE else (top_max - top_v)
        if not Z.FORCE and top_sl.size and int(top_sl.min()) < 0:
            raise Z.ProofError(f"{tag}: value exceeds {max_bits}-bit ceiling")
        c_tsl = sp.col(f"{tag}.tsl", top_sl, phase=1)
        sp.zero(c_tsl.ex - (Z.Ex.const(top_max) - lcols[-1].ex), tag=f"{tag}.top_cap")
        cir.lookup("rng128", sp.nv, [c_tsl.ex], sel=sp.sel(), vals=[top_sl],
                   sel_vals=np.ones(sp.content, dtype=np.int64))
    return lcols


def add_signed_i14_col(cir: Z.Circuit, sp, name: str, vals_1d: np.ndarray, *, max_abs_bits: int = 14):
    """Add signed integer column `c_val` with `|val| < 2^{max_abs_bits}` (default `14` -> `< 16,384`;
    pass `13` for strict `<= 8,191` or `12` for strict `<= 4,095`). Returns `(c_val, c_sgn, c_abs)`."""
    v = np.asarray(vals_1d, dtype=np.int64).reshape(-1)
    sgn = (v < 0).astype(np.uint8)
    ab = np.abs(v).astype(np.int64)
    c_val = sp.col(name, v, phase=1)
    c_sgn = sp.col(f"{name}.sgn", sgn, phase=1)
    c_abs = sp.col(f"{name}.abs", ab, phase=1)
    sp.zero(c_sgn.ex * (c_sgn.ex - Z.Ex.const(1)), tag=f"{name}.sgn_bool")
    sp.zero(c_val.ex - (Z.Ex.const(1) - Z.Ex.const(2) * c_sgn.ex) * c_abs.ex, tag=f"{name}.sign_eq")
    if max_abs_bits >= 14:
        range_check(cir, sp, f"{name}.abs", c_abs, ab, N_LIMBS_U14)
    else:
        range_check_exact_bits(cir, sp, f"{name}.abs", c_abs, ab, max_abs_bits)
    return c_val, c_sgn, c_abs


def add_rng128_and_exp14_tables(ctx: G.Ctx, cir: Z.Circuit):
    """Register shared ZK-blinded (`blind_double = True`) `rng128` and Q29-verified `exp14` tables."""
    tx_128 = np.arange(LIMB_BASE, dtype=np.int64)
    lk_rng = cir.lookups["rng128"] = Z.Lookup("rng128")
    lk_rng.table = (LIMB_BITS + 1, [Z.Ex.atom(Z.IndexP(list(range(LIMB_BITS)), 1))])
    lk_rng.table_vals = [tx_128]
    lk_rng.mult = cir.vec("mult:rng128", LIMB_BITS + 1, 1 << (LIMB_BITS + 1), phase=1, tail=0)
    lk_rng.mult.is_ext = True
    lk_rng.blind_double = True

    sp_exp = ctx.space("exp14", [("i", EXP14_BITS)], padded=False, content=EXP14_LEN)
    c_e29 = sp_exp.col("e29", _EXP29_VALS, phase=1)
    c_r29 = sp_exp.col("r29", _EXP29_REMS, phase=1)
    c_e14 = sp_exp.col("e14", _EXP14_VALS, phase=1)
    c_r14 = sp_exp.col("r14", _EXP14_REMS, phase=1)

    ind0 = sp_exp.ind(i=0)
    sel_step = sp_exp.lt("i", EXP14_LEN - 1)
    ind_last = sp_exp.ind(i=EXP14_LEN - 1)
    sp_exp.zero(ind0 * (c_e29.ex - Z.Ex.const(EXP29_SCALE)), tag="exp14.init")
    sp_exp.zero(
        sel_step * (
            Z.Ex.const(EXP29_STEP) * c_e29.ex + Z.Ex.const(1 << (EXP29_SHIFT - 1))
            - (Z.Ex.const(EXP29_SCALE) * c_e29.on(sp_exp, shift=1) + c_r29.ex)
        ),
        tag="exp14.step",
    )
    sp_exp.zero(ind_last * c_r29.ex, tag="exp14.r29.zoff")
    sp_exp.zero(
        c_e29.ex + Z.Ex.const(EXP29_TO_14_HALF) - (Z.Ex.const(1 << EXP29_TO_14_SHIFT) * c_e14.ex + c_r14.ex),
        tag="exp14.round14",
    )
    range_check_exact_bits(cir, sp_exp, "exp14.r29", c_r29, _EXP29_REMS, EXP29_SHIFT)
    range_check_exact_bits(cir, sp_exp, "exp14.r14", c_r14, _EXP14_REMS, EXP29_TO_14_SHIFT)
    range_check_exact_bits(cir, sp_exp, "exp14.e14", c_e14, _EXP14_VALS, 15)

    full_len = 1 << EXP14_BITS
    i_full = np.arange(full_len, dtype=np.int64)
    e14_full = np.zeros(full_len, dtype=np.int64)
    e14_full[:EXP14_LEN] = _EXP14_VALS
    act_full = np.zeros(full_len, dtype=np.int64)
    act_full[:EXP14_LEN] = 1
    lk_exp = cir.lookups["exp14"] = Z.Lookup("exp14")
    lk_exp.table = (
        EXP14_BITS + 1,
        [
            Z.Ex.atom(Z.IndexP(list(range(EXP14_BITS)), 1)),
            Z.Ex.atom(Z.View(c_e14.vec, varmap=list(range(EXP14_BITS)))),
            Z.Ex.atom(Z.SelLt(list(range(EXP14_BITS)), EXP14_LEN)),
        ],
    )
    lk_exp.table_vals = [i_full, e14_full, act_full]
    lk_exp.mult = cir.vec("mult:exp14", EXP14_BITS + 1, 1 << (EXP14_BITS + 1), phase=1, tail=0)
    lk_exp.mult.is_ext = True
    lk_exp.blind_double = True


def bind_scalar_from_space(
    cir: Z.Circuit,
    *,
    dst_sp,
    dst_col,
    src_vec,
    src_offset: int,
    tag: str,
    broadcast: bool = True,
):
    """Bind scalar `src_vec[src_offset]` to `dst_col` across `dst_sp` with ALL bits of both views live!"""
    nv_max = max(dst_sp.nv, src_vec.nbits)
    ind0 = Z.Ex.atom(Z.SelLt(list(range(nv_max)), 1))
    ex_dst = Z.Ex.atom(Z.View(dst_col.vec, varmap=list(range(dst_sp.nv))))
    ex_src = Z.Ex.atom(Z.View(src_vec, varmap=list(range(src_vec.nbits)), shift=int(src_offset)))
    cir.zero(nv_max, ind0 * (ex_dst - ex_src), tag=tag)
    if broadcast and dst_sp.content > 1:
        sel_step = Z.Ex.atom(Z.SelLt(list(range(dst_sp.nv)), dst_sp.content - 1))
        dst_sp.zero(sel_step * (dst_col.on(dst_sp, shift=1) - dst_col.ex), tag=f"{tag}.bcast")


def add_seed_mod_draws(
    ctx: G.Ctx,
    *,
    name: str,
    n_draws: int,
    spot_seed_pub_atoms: list[R2.PublicAtom],
    spot_seed_vals: np.ndarray,
    mod_n_1d: np.ndarray,
    domain_draw: int,
    seed_bits: int = 24,
    min_s_bits: int = 1,
    B=None,
):
    """Compile `n_draws` canonical `< P` seed-derived modular draws:
    `w0[i] = Poseidon2(Public(spot_seed), i, ..., domain_draw, TAG_DRAW)[0]`,
    `w0[i] == q[i] * mod_n[i] + slo[i]` over Z with `0 <= slo[i] < mod_n[i] <= 2^seed_bits`!
    Returns `(sp_draw, c_slo, c_mod_n)` where active rows sit at `r == 0` (stride = 4)."""
    r_bits = 2
    s_bits = safe_grid_s_bits(n_draws, 1 << r_bits, min_s_bits=min_s_bits)
    stride = 1 << r_bits
    n_content = n_draws * stride
    sp = ctx.space(name, [("s", s_bits), ("r", r_bits)], padded=False, content=n_content)
    Bk = P2M._p2_backend(B)

    inputs = np.zeros((12, n_content), dtype=np.uint64)
    bases = np.arange(n_draws, dtype=np.int64) * stride
    st_seed = np.zeros((12, n_draws), dtype=np.uint64)
    ss4 = np.asarray(spot_seed_vals, dtype=np.uint64) % np.uint64(P)
    st_seed[:4, :] = ss4[:, None]
    st_seed[4, :] = np.arange(n_draws, dtype=np.uint64) % np.uint64(P)
    st_seed[10, :] = np.uint64(domain_draw % P)
    st_seed[11, :] = np.uint64(P2M.TAG_DRAW)
    inputs[:, bases] = st_seed
    out_seed = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st_seed), Bk, trace=False)), dtype=np.uint64)
    w0_all = out_seed[0, :]

    mn_u64 = np.asarray(mod_n_1d, dtype=np.uint64).reshape(n_draws)
    slo_arr = np.zeros(n_content, dtype=np.uint64)
    shi_arr = np.zeros(n_content, dtype=np.uint64)
    slo_arr[bases] = w0_all % mn_u64
    shi_arr[bases] = w0_all // mn_u64

    pose = G.PoseRegion(sp, inputs=inputs, B=Bk)
    c_slo = sp.col("seed_lo", slo_arr, phase=1)
    c_shi = sp.col("seed_hi", shi_arr, phase=1)

    ind_r0 = sp.ind(r=0)
    ex_s_idx = Z.Ex.atom(Z.IndexP(sp.vars("s"), 1))
    for j in range(4):
        sp.zero(ind_r0 * (pose.I(j).ex - Z.Ex.atom(spot_seed_pub_atoms[j])), tag=f"{name}.in{j}")
    sp.zero(ind_r0 * (pose.I(4).ex - ex_s_idx), tag=f"{name}.sidx")
    for j in range(5, 10):
        sp.zero(ind_r0 * pose.I(j).ex, tag=f"{name}.z{j}")
    sp.zero(ind_r0 * (pose.I(10).ex - Z.Ex.const(domain_draw % P)), tag=f"{name}.dom")
    sp.zero(ind_r0 * (pose.I(11).ex - Z.Ex.const(P2M.TAG_DRAW)), tag=f"{name}.tag")

    c_mod_n = P2M.add_canonical_goldilocks_split(
        ctx, sp, name=name, ind_r0=ind_r0, val_ex=pose.O(0).ex,
        w0_all=w0_all, item_bases=bases, n_content=n_content,
        c_slo=c_slo, c_shi=c_shi, seed_lo_arr=slo_arr, seed_hi_arr=shi_arr,
        seed_bits=seed_bits, mod_n=np.asarray(mod_n_1d, dtype=np.int64),
    )
    sel_unused = sp.sel() - ind_r0
    for j in range(12):
        sp.zero(sel_unused * pose.I(j).ex, tag=f"{name}.unused.I{j}")
    return sp, c_slo, c_mod_n


def add_pow_vec(cir: Z.Circuit, name: str, nbits: int, content: int, ch_atom: R2.ChallengeAtom):
    """Create a Phase-10 challenge power vector `v[i] = ch^i` for `i in [0, content)`."""
    v = cir.vec(name, nbits, content, phase=10, tail=0)
    v.is_ext = True
    ex_v = Z.Ex.atom(Z.View(v))
    ex_nxt = Z.Ex.atom(Z.View(v, shift=1))
    ex_ch = Z.Ex.atom(ch_atom)
    cir.zero(nbits, Z.Ex.atom(Z.SelLt(list(range(nbits)), 1)) * (ex_v - Z.Ex.const(1)), tag=f"{name}.init")
    if content > 1:
        cir.zero(nbits, Z.Ex.atom(Z.SelLt(list(range(nbits)), content - 1)) * (ex_nxt - ex_ch * ex_v), tag=f"{name}.step")
    return v


def eval_pow_arr(r_ext, length: int) -> np.ndarray:
    out = np.zeros((3, length), dtype=np.uint64)
    cur = ONE
    for i in range(length):
        out[:, i] = cur
        cur = hmul(cur, r_ext)
    return out


def pack_mul_poly(b0_var: int, b1_var: int) -> Z.Ex:
    e0 = Z.Ex.atom(Z.IndexP([b0_var], 1))
    e1 = Z.Ex.atom(Z.IndexP([b1_var], 1))
    o0 = Z.Ex.const(1) - e0
    o1 = Z.Ex.const(1) - e1
    return (
        o0 * o1 * Z.Ex.const(1)
        + e0 * o1 * Z.Ex.const(P2M.PACK_SHIFT1)
        + o0 * e1 * Z.Ex.const(P2M.PACK_SHIFT2)
        + e0 * e1 * Z.Ex.const(P2M.PACK_SHIFT3)
    )


def bind_packed_i15_to_sponge(
    cir: Z.Circuit,
    *,
    tag: str,
    n_items: int,
    sp_vec,                  # axes: [("s", s_vec_bits), ("k", k_bits)], K = 1 << k_bits = 32 * n_blk
    c_val,                   # signed column on sp_vec in (-16384, +16384)
    sp_p2,                   # PoseRegion space [("s", s_p2_bits), ("r", r_p2_bits)]
    c_p2_msg: list,          # 8 message columns on sp_p2
    r_blk_offset: int,       # starting block offset `r` in sp_p2
    n_blk: int,              # K // 32 (>= 1)
    v_alpha_item,            # Phase-10 power vector over items (nbits >= max(s_vec_bits, s_p2_bits))
    v_pw_blk,                # Phase-10 power vector over blocks (nbits >= blk_bits)
    v_pw_lane,               # Phase-10 power vector over 8 lanes (nbits == 6, content == 8)
    ch_lane: R2.ChallengeAtom,
    p2_msgs_slice_3d: np.ndarray,  # (n_items, n_blk, 8) uint64 for Phase-10 witness filling!
):
    """Bind unpacked `sp_vec` (`n_items × (32 * n_blk)`) 1-to-1 to `pack4_i15` sponge blocks in `sp_p2`!
    Returns a Phase-10 filler function `fill_fn(pw_blk_arr, pw_lane_arr)`."""
    item_nb = v_alpha_item.nbits
    pw_nb = v_pw_blk.nbits
    v_rlc = cir.vec(f"{tag}.rlc", item_nb, n_items, phase=10, tail=0)
    v_rlc.is_ext = True

    k_vars = sp_vec.vars("k")
    s_vars_v = sp_vec.vars("s")
    s_vmap_v = s_vars_v + [("const", 0)] * (item_nb - len(s_vars_v))
    pm = pack_mul_poly(k_vars[0], k_vars[1])
    pw_lane_v = Z.Ex.atom(Z.View(v_pw_lane, varmap=k_vars[2:5] + [("const", 0)] * 3))
    if n_blk == 1:
        pw_blk_v = Z.Ex.const(1)
    else:
        b_vars = k_vars[5:]
        pw_blk_v = Z.Ex.atom(Z.View(v_pw_blk, varmap=b_vars + [("const", 0)] * (pw_nb - len(b_vars))))

    cir.sumzero(
        sp_vec.nv,
        sp_vec.sel() * Z.Ex.atom(Z.View(v_alpha_item, varmap=s_vmap_v)) * (
            pw_blk_v * pw_lane_v * pm * (c_val.ex + Z.Ex.const(P2M.PACK_BIAS))
            - sp_vec.ind(k=0) * Z.Ex.atom(Z.View(v_rlc, varmap=s_vmap_v))
        ),
        eq_vars=(), tag=f"{tag}.lhs",
    )

    ex_rlane = Z.Ex.atom(ch_lane)
    ch_pows = [Z.Ex.const(1)]
    for _j in range(1, P2M.WORDS_PER_PERM):
        ch_pows.append(ch_pows[-1] * ex_rlane)
    lane_fold = sum(
        (ch_pows[j] * (c_p2_msg[j].on(sp_p2, shift=r_blk_offset) if r_blk_offset else c_p2_msg[j].ex)
         for j in range(P2M.WORDS_PER_PERM)),
        Z.Ex.const(0),
    )
    s_vars_p = sp_p2.vars("s")
    s_vmap_p = s_vars_p + [("const", 0)] * (item_nb - len(s_vars_p))
    if n_blk == 1:
        pw_blk_p = Z.Ex.const(1)
    else:
        blk_bits = (n_blk - 1).bit_length()
        pw_blk_p = Z.Ex.atom(Z.View(v_pw_blk, varmap=sp_p2.vars("r")[:blk_bits] + [("const", 0)] * (pw_nb - blk_bits)))

    cir.sumzero(
        sp_p2.nv,
        sp_p2.sel() * sp_p2.lt("r", n_blk) * Z.Ex.atom(Z.View(v_alpha_item, varmap=s_vmap_p)) * (
            pw_blk_p * lane_fold - sp_p2.ind(r=0) * Z.Ex.atom(Z.View(v_rlc, varmap=s_vmap_p))
        ),
        eq_vars=(), tag=f"{tag}.rhs",
    )

    def _fill(pw_blk_arr: np.ndarray, pw_lane_arr: np.ndarray):
        W = np.zeros((3, n_blk, P2M.WORDS_PER_PERM), dtype=np.uint64)
        for b in range(n_blk):
            pb = ONE if n_blk == 1 else (int(pw_blk_arr[0, b]), int(pw_blk_arr[1, b]), int(pw_blk_arr[2, b]))
            for j in range(P2M.WORDS_PER_PERM):
                pj = (int(pw_lane_arr[0, j]), int(pw_lane_arr[1, j]), int(pw_lane_arr[2, j]))
                W[:, b, j] = hmul(pb, pj)
        W_f = W.reshape(3, n_blk * P2M.WORDS_PER_PERM)
        M_f = (np.asarray(p2_msgs_slice_3d, dtype=np.uint64) % np.uint64(P)).reshape(n_items, n_blk * P2M.WORDS_PER_PERM)
        rlc = np.zeros((3, n_items), dtype=np.uint64)
        for limb in range(3):
            wl = W_f[limb]
            acc = np.zeros(n_items, dtype=np.uint64)
            for c0 in range(0, wl.size, 64):
                c1 = min(c0 + 64, wl.size)
                prods = _CPU.mul(M_f[:, c0:c1], wl[None, c0:c1])
                for cc in range(c1 - c0):
                    acc = _CPU.add(acc, prods[:, cc])
            rlc[limb] = acc
        v_rlc.vals = rlc

    return _fill


def bind_packed_kv_pair_to_sponge(
    cir: Z.Circuit,
    *,
    tag: str,
    n_items: int,            # m_at * n_pages
    sp_amac,                 # axes: [("s", s_kv_s), ("tau", tau_bits), ("d", hd_bits)]
    c_k,                     # signed K column on sp_amac in (-16384, +16384)
    c_v,                     # signed V column on sp_amac in (-16384, +16384)
    sp_p2,                   # PoseRegion space [("s", s_p2_bits), ("r", r_p2_bits)]
    c_p2_msg: list,          # 8 message columns on sp_p2
    r_blk_offset: int,
    n_blk: int,              # (16 * 2 * hd_max) // 32
    v_alpha_item,            # Phase-10 power vector over KV-page items (nbits >= max(s_kv_bits, s_p2_bits))
    v_pw_blk,                # Phase-10 power vector over blocks
    v_pw_lane,               # Phase-10 power vector over 8 lanes (nbits == 6, content == 8)
    ch_lane: R2.ChallengeAtom,
    p2_msgs_slice_3d: np.ndarray,  # (n_items, n_blk, 8) uint64
):
    """Bind interleaved `(K, V)` pages directly from `sp_amac` (`(s, tau, d)`) to `sp_p2` WITHOUT allocating an extra
    `2x`-size `atn.kvi` space.  Bit layout of a 16-token KV page is `[tau_in_page (4b), is_V (1b), d (hd_bits)]`."""
    item_nb = v_alpha_item.nbits
    pw_nb = v_pw_blk.nbits
    v_rlc = cir.vec(f"{tag}.rlc", item_nb, n_items, phase=10, tail=0)
    v_rlc.is_ext = True

    am_d = sp_amac.vars("d")
    am_tau = sp_amac.vars("tau")
    am_s = sp_amac.vars("s")
    assert len(am_d) >= 4 and len(am_tau) >= 4, "KV pages require hd_max >= 16 and t_pad >= 16"

    pm = pack_mul_poly(am_d[0], am_d[1])
    k_vars_k = am_d + [("const", 0)] + am_tau[:4]
    k_vars_v = am_d + [("const", 1)] + am_tau[:4]
    pw_lane_k = Z.Ex.atom(Z.View(v_pw_lane, varmap=k_vars_k[2:5] + [("const", 0)] * 3))
    pw_lane_v = Z.Ex.atom(Z.View(v_pw_lane, varmap=k_vars_v[2:5] + [("const", 0)] * 3))
    if n_blk == 1:
        pw_blk_k = Z.Ex.const(1)
        pw_blk_v = Z.Ex.const(1)
    else:
        b_k = k_vars_k[5:]
        b_v = k_vars_v[5:]
        pw_blk_k = Z.Ex.atom(Z.View(v_pw_blk, varmap=b_k + [("const", 0)] * (pw_nb - len(b_k))))
        pw_blk_v = Z.Ex.atom(Z.View(v_pw_blk, varmap=b_v + [("const", 0)] * (pw_nb - len(b_v))))

    s_page_vars = am_tau[4:] + am_s
    s_vmap_v = s_page_vars + [("const", 0)] * (item_nb - len(s_page_vars))
    ind_page0 = sp_amac.ind(d=0) * Z.Ex.atom(Z.SelLt(am_tau[:4], 1))
    term_k = pw_blk_k * pw_lane_k * pm * (c_k.ex + Z.Ex.const(P2M.PACK_BIAS))
    term_v = pw_blk_v * pw_lane_v * pm * (c_v.ex + Z.Ex.const(P2M.PACK_BIAS))

    cir.sumzero(
        sp_amac.nv,
        sp_amac.sel() * Z.Ex.atom(Z.View(v_alpha_item, varmap=s_vmap_v)) * (
            (term_k + term_v) - ind_page0 * Z.Ex.atom(Z.View(v_rlc, varmap=s_vmap_v))
        ),
        eq_vars=(), tag=f"{tag}.lhs",
    )

    ex_rlane = Z.Ex.atom(ch_lane)
    ch_pows = [Z.Ex.const(1)]
    for _j in range(1, P2M.WORDS_PER_PERM):
        ch_pows.append(ch_pows[-1] * ex_rlane)
    lane_fold = sum(
        (ch_pows[j] * (c_p2_msg[j].on(sp_p2, shift=r_blk_offset) if r_blk_offset else c_p2_msg[j].ex)
         for j in range(P2M.WORDS_PER_PERM)),
        Z.Ex.const(0),
    )
    s_vars_p = sp_p2.vars("s")
    s_vmap_p = s_vars_p + [("const", 0)] * (item_nb - len(s_vars_p))
    if n_blk == 1:
        pw_blk_p = Z.Ex.const(1)
    else:
        blk_bits = (n_blk - 1).bit_length()
        pw_blk_p = Z.Ex.atom(Z.View(v_pw_blk, varmap=sp_p2.vars("r")[:blk_bits] + [("const", 0)] * (pw_nb - blk_bits)))

    cir.sumzero(
        sp_p2.nv,
        sp_p2.sel() * sp_p2.lt("r", n_blk) * Z.Ex.atom(Z.View(v_alpha_item, varmap=s_vmap_p)) * (
            pw_blk_p * lane_fold - sp_p2.ind(r=0) * Z.Ex.atom(Z.View(v_rlc, varmap=s_vmap_p))
        ),
        eq_vars=(), tag=f"{tag}.rhs",
    )

    def _fill(pw_blk_arr: np.ndarray, pw_lane_arr: np.ndarray):
        W = np.zeros((3, n_blk, P2M.WORDS_PER_PERM), dtype=np.uint64)
        for b in range(n_blk):
            pb = ONE if n_blk == 1 else (int(pw_blk_arr[0, b]), int(pw_blk_arr[1, b]), int(pw_blk_arr[2, b]))
            for j in range(P2M.WORDS_PER_PERM):
                pj = (int(pw_lane_arr[0, j]), int(pw_lane_arr[1, j]), int(pw_lane_arr[2, j]))
                W[:, b, j] = hmul(pb, pj)
        W_f = W.reshape(3, n_blk * P2M.WORDS_PER_PERM)
        M_f = (np.asarray(p2_msgs_slice_3d, dtype=np.uint64) % np.uint64(P)).reshape(n_items, n_blk * P2M.WORDS_PER_PERM)
        rlc = np.zeros((3, n_items), dtype=np.uint64)
        for limb in range(3):
            wl = W_f[limb]
            acc = np.zeros(n_items, dtype=np.uint64)
            for c0 in range(0, wl.size, 64):
                c1 = min(c0 + 64, wl.size)
                prods = _CPU.mul(M_f[:, c0:c1], wl[None, c0:c1])
                for cc in range(c1 - c0):
                    acc = _CPU.add(acc, prods[:, cc])
            rlc[limb] = acc
        v_rlc.vals = rlc

    return _fill


def add_onehot_slice_extract(
    ctx: G.Ctx,
    cir: Z.Circuit,
    *,
    name: str,
    n_items: int,
    n_slices: int,           # power of 2: K // slice_w
    slice_w: int,            # power of 2 (e.g. t_o)
    sp_vec,                  # [("s", s_vec_bits), ("k", k_bits)], K = n_slices * slice_w
    c_vec_cols: list,        # list of columns on sp_vec to slice simultaneously using the SAME 1-hot selector!
    vec_arrays_3d: list[np.ndarray],  # each shape (n_items, n_slices, slice_w) int64
    sp_slot,                 # [("s", s_slot_bits)]
    c_ridx,                  # slice index column on sp_slot
    ridx_1d: np.ndarray,     # (n_items,) int64 in [0, n_slices)
    v_alpha_item,            # Phase-10 power vector on items
    v_alpha_out,             # Phase-10 power vector on (s, o) of length n_items * slice_w
):
    """Extract dynamic witness-drawn slice `ridx[s]` (`slice_w` elements) simultaneously from one or
    more `(n_items, n_slices * slice_w)` columns via a verified 1-hot bitmap `(s, r)`.
    Returns `(sp_out, extracted_cols_list)`."""
    r_bits = (n_slices - 1).bit_length()
    o_bits = (slice_w - 1).bit_length()
    assert (1 << r_bits) == n_slices and (1 << o_bits) == slice_w

    s_sel_bits = safe_grid_s_bits(n_items, n_slices, min_s_bits=sp_slot.nv)
    sp_sel = ctx.space(f"{name}.sel", [("s", s_sel_bits), ("r", r_bits)], padded=False, content=n_items * n_slices)
    r_grid = np.arange(n_slices, dtype=np.int64)[None, :]
    sel_2d = (r_grid == np.asarray(ridx_1d, dtype=np.int64)[:, None]).astype(np.uint8)
    if not Z.FORCE and not bool(np.all(sel_2d.sum(axis=1) == 1)):
        raise Z.ProofError(f"{name}: slice index out of [0, {n_slices})")
    c_sel = sp_sel.col("b", sel_2d.reshape(-1), phase=1)
    sp_sel.zero(c_sel.ex * (c_sel.ex - Z.Ex.const(1)), tag=f"{name}.sel_bool")

    r_idx_ex = Z.Ex.atom(Z.IndexP(sp_sel.vars("r"), 1))
    s_for_slot = sp_sel.vars("s")[:min(s_sel_bits, sp_slot.nv)] + [("const", 0)] * max(0, sp_slot.nv - s_sel_bits)
    sp_sel.zero(c_sel.ex * (r_idx_ex - Z.Ex.atom(Z.View(c_ridx.vec, varmap=s_for_slot))), tag=f"{name}.sel_idx")

    item_nb = v_alpha_item.nbits
    s_for_alpha = sp_sel.vars("s") + [("const", 0)] * (item_nb - s_sel_bits)
    cir.sumzero(
        sp_sel.nv,
        sp_sel.sel() * Z.Ex.atom(Z.View(v_alpha_item, varmap=s_for_alpha)) * (c_sel.ex - sp_sel.ind(r=0)),
        eq_vars=(), tag=f"{name}.sel_sum1",
    )

    s_out_bits = safe_grid_s_bits(n_items, slice_w, min_s_bits=sp_slot.nv)
    sp_out = ctx.space(f"{name}.out", [("s", s_out_bits), ("o", o_bits)], padded=False, content=n_items * slice_w)

    # Map `(s, k)` on `sp_vec`: low `o_bits` of `k` = `o`, upper `r_bits` of `k` = `r`!
    k_vars = sp_vec.vars("k")
    o_vars_v = k_vars[:o_bits]
    r_vars_v = k_vars[o_bits:]
    s_vars_v = sp_vec.vars("s")
    sel_vmap_v = r_vars_v + s_vars_v[:min(len(s_vars_v), s_sel_bits)] + [("const", 0)] * max(0, s_sel_bits - len(s_vars_v))
    out_nb = v_alpha_out.nbits
    aout_vmap_v = o_vars_v + s_vars_v + [("const", 0)] * (out_nb - o_bits - len(s_vars_v))
    out_vmap_v = o_vars_v + s_vars_v[:min(len(s_vars_v), s_out_bits)] + [("const", 0)] * max(0, s_out_bits - len(s_vars_v))
    ind_r0_v = Z.Ex.atom(Z.SelLt(r_vars_v, 1))
    sel_on_vec = Z.Ex.atom(Z.View(c_sel.vec, varmap=sel_vmap_v))
    aout_on_vec = Z.Ex.atom(Z.View(v_alpha_out, varmap=aout_vmap_v))

    out_cols = []
    for idx_c, (c_src, arr_3d) in enumerate(zip(c_vec_cols, vec_arrays_3d)):
        extracted_2d = np.einsum("sr,sro->so", sel_2d.astype(np.int64), np.asarray(arr_3d, dtype=np.int64))
        c_ext = sp_out.col(f"v{idx_c}", extracted_2d.reshape(-1), phase=1)
        cir.sumzero(
            sp_vec.nv,
            sp_vec.sel() * aout_on_vec * (
                sel_on_vec * c_src.ex - ind_r0_v * Z.Ex.atom(Z.View(c_ext.vec, varmap=out_vmap_v))
            ),
            eq_vars=(), tag=f"{name}.fold{idx_c}",
        )
        out_cols.append(c_ext)
    return sp_out, out_cols


def add_positive_rmsnorm_check(
    cir: Z.Circuit,
    *,
    tag: str,
    n_items: int,
    sp_slot,                 # [("s", slot_bits)], content = n_items
    sp_vec,                  # [("s", s_vec_bits), ("k", k_bits)], content = n_items * K
    c_hraw,                  # signed input column on sp_vec
    hraw_2d: np.ndarray,     # (n_items, K) int64
    c_gamma,                 # signed gamma column on sp_vec
    gamma_2d: np.ndarray,    # (n_items, K) int64
    c_xout,                  # signed normalized output column on sp_vec
    xout_2d: np.ndarray,     # (n_items, K) int64
    v_alpha_item,            # Phase-10 power vector on items
    c_is_active=None,        # optional Boolean column on sp_slot (`1` = RMSNorm, `0` = bypass `x_out == h_raw`)
    is_active_1d: np.ndarray | None = None,
):
    """Enforce integer-safe positive-root downstream RMSNorm (`rs_lo in [0, 2^21)`, `rs_lo_u in [0, 2^35)`)."""
    act = np.ones(n_items, dtype=np.uint8) if is_active_1d is None else np.asarray(is_active_1d, dtype=np.uint8)
    act_ex_slot = Z.Ex.const(1) if c_is_active is None else c_is_active.ex

    nsq_v = np.sum(hraw_2d * hraw_2d, axis=1).astype(np.int64)
    nd_sl = np.where(act == 1, nsq_v - NORM_FLOOR_FIXED, 0).astype(np.int64)
    if not Z.FORCE and bool(np.any(act == 1)) and int(nd_sl[act == 1].min()) < 0:
        raise Z.ProofError(f"{tag}: RMSNorm non-degeneracy floor violated")

    c_nsq = sp_slot.col(f"{tag}.nsq", nsq_v, phase=1)
    c_ndsl = sp_slot.col(f"{tag}.ndsl", nd_sl, phase=1)
    sp_slot.zero(act_ex_slot * (c_nsq.ex - Z.Ex.const(NORM_FLOOR_FIXED) - c_ndsl.ex), tag=f"{tag}.nd_floor")
    if c_is_active is not None:
        sp_slot.zero((Z.Ex.const(1) - act_ex_slot) * c_ndsl.ex, tag=f"{tag}.nd_zoff")
    range_check(cir, sp_slot, f"{tag}.ndsl", c_ndsl, nd_sl, N_LIMBS_U42)

    s_vars_v = sp_vec.vars("s")
    slot_vmap = s_vars_v[:min(len(s_vars_v), sp_slot.nv)] + [("const", 0)] * max(0, sp_slot.nv - len(s_vars_v))
    alpha_vmap = s_vars_v + [("const", 0)] * (v_alpha_item.nbits - len(s_vars_v))
    cir.sumzero(
        sp_vec.nv,
        sp_vec.sel() * Z.Ex.atom(Z.View(v_alpha_item, varmap=alpha_vmap)) * (
            c_hraw.ex * c_hraw.ex - sp_vec.ind(k=0) * Z.Ex.atom(Z.View(c_nsq.vec, varmap=slot_vmap))
        ),
        eq_vars=(), tag=f"{tag}.nsq_sum",
    )

    ru = np.where(act == 1, nsq_v // RSQRT_DIV, 1).astype(np.int64)
    rrem = np.where(act == 1, nsq_v % RSQRT_DIV, 0).astype(np.int64)
    if not Z.FORCE and bool(np.any(act == 1)) and int(ru[act == 1].min()) < 1:
        raise Z.ProofError(f"{tag}: rsqrt_u < 1 (min norm_sq={int(nsq_v[act == 1].min())})")
    ru_pos = np.maximum(ru, 1)
    rlo = np.zeros(n_items, dtype=np.int64)
    rhi = np.zeros(n_items, dtype=np.int64)
    for s in range(n_items):
        u_s = int(ru_pos[s])
        lo_s = int(math.isqrt(RSQRT_SCALE_SQ // u_s))
        while (lo_s + 1) * (lo_s + 1) * u_s <= RSQRT_SCALE_SQ:
            lo_s += 1
        while lo_s * lo_s * u_s > RSQRT_SCALE_SQ:
            lo_s -= 1
        rlo[s] = lo_s
        rhi[s] = lo_s if lo_s * lo_s * u_s == RSQRT_SCALE_SQ else (lo_s + 1)

    rlou = ru * rlo
    rdiff = rhi - rlo
    rls = RSQRT_SCALE_SQ - rlou * rlo
    rhs = rlou * rlo + 2 * rdiff * rlou + rdiff * ru - RSQRT_SCALE_SQ
    ru_m1 = ru - 1

    c_ru = sp_slot.col(f"{tag}.ru", ru, phase=1)
    c_rum1 = sp_slot.col(f"{tag}.rum1", ru_m1, phase=1)
    c_rrem = sp_slot.col(f"{tag}.rrem", rrem, phase=1)
    c_rlo = sp_slot.col(f"{tag}.rlo", rlo, phase=1)
    c_rhi = sp_slot.col(f"{tag}.rhi", rhi, phase=1)
    c_rlou = sp_slot.col(f"{tag}.rlou", rlou, phase=1)
    c_rdiff = sp_slot.col(f"{tag}.rdiff", rdiff, phase=1)
    c_rls = sp_slot.col(f"{tag}.rls", rls, phase=1)
    c_rhs = sp_slot.col(f"{tag}.rhs", rhs, phase=1)

    sp_slot.zero(act_ex_slot * (c_nsq.ex - (Z.Ex.const(RSQRT_DIV) * c_ru.ex + c_rrem.ex)), tag=f"{tag}.ru_div")
    if c_is_active is not None:
        sp_slot.zero((Z.Ex.const(1) - act_ex_slot) * (c_ru.ex - Z.Ex.const(1)), tag=f"{tag}.ru_byp")
        sp_slot.zero((Z.Ex.const(1) - act_ex_slot) * c_rrem.ex, tag=f"{tag}.rrem_zoff")
    sp_slot.zero(c_rum1.ex - (c_ru.ex - Z.Ex.const(1)), tag=f"{tag}.ru_ge1")
    sp_slot.zero(c_rdiff.ex - (c_rhi.ex - c_rlo.ex), tag=f"{tag}.rdiff_eq")
    sp_slot.zero(c_rdiff.ex * (c_rdiff.ex - Z.Ex.const(1)), tag=f"{tag}.rdiff_bool")
    sp_slot.zero(c_rlou.ex - c_ru.ex * c_rlo.ex, tag=f"{tag}.rlou_eq")
    sp_slot.zero(Z.Ex.const(RSQRT_SCALE_SQ) - c_rlou.ex * c_rlo.ex - c_rls.ex, tag=f"{tag}.lo_enc")
    sp_slot.zero(
        c_rlou.ex * c_rlo.ex + Z.Ex.const(2) * c_rdiff.ex * c_rlou.ex + c_rdiff.ex * c_ru.ex
        - Z.Ex.const(RSQRT_SCALE_SQ) - c_rhs.ex,
        tag=f"{tag}.hi_enc",
    )
    range_check(cir, sp_slot, f"{tag}.rum1", c_rum1, ru_m1, N_LIMBS_U28)
    range_check(cir, sp_slot, f"{tag}.rrem", c_rrem, rrem, N_LIMBS_U14)
    range_check(cir, sp_slot, f"{tag}.rlo", c_rlo, rlo, N_LIMBS_U21)
    range_check(cir, sp_slot, f"{tag}.rlou", c_rlou, rlou, N_LIMBS_U35)
    range_check(cir, sp_slot, f"{tag}.rls", c_rls, rls, N_LIMBS_U42)
    range_check(cir, sp_slot, f"{tag}.rhs", c_rhs, rhs, N_LIMBS_U42)

    rlo_v = Z.Ex.atom(Z.View(c_rlo.vec, varmap=slot_vmap))
    act_v = Z.Ex.const(1) if c_is_active is None else Z.Ex.atom(Z.View(c_is_active.vec, varmap=slot_vmap))
    rprod_2d = hraw_2d * rlo[:, None]
    err_2d = RMS_DIV * xout_2d - rprod_2d * gamma_2d
    rsp_2d = np.where(act[:, None] == 1, RMS_TOL_CAP + err_2d, 0).astype(np.int64)
    rsm_2d = np.where(act[:, None] == 1, RMS_TOL_CAP - err_2d, 0).astype(np.int64)
    if not Z.FORCE:
        if bool(np.any(act == 1)) and (int(rsp_2d.min()) < 0 or int(rsm_2d.min()) < 0):
            raise Z.ProofError(f"{tag}: downstream RMSNorm tolerance exceeded (max |err|={int(np.abs(err_2d[act == 1]).max())})")
        if bool(np.any(act == 0)) and not np.array_equal(xout_2d[act == 0], hraw_2d[act == 0]):
            raise Z.ProofError(f"{tag}: bypass RMSNorm requires x_out == h_raw")

    c_rprod = sp_vec.col(f"{tag}.rprod", rprod_2d.reshape(-1), phase=1)
    c_rsp = sp_vec.col(f"{tag}.rsp", rsp_2d.reshape(-1), phase=1)
    c_rsm = sp_vec.col(f"{tag}.rsm", rsm_2d.reshape(-1), phase=1)
    sp_vec.zero(c_rprod.ex - c_hraw.ex * rlo_v, tag=f"{tag}.rprod_eq")
    if c_is_active is not None:
        sp_vec.zero((Z.Ex.const(1) - act_v) * (c_xout.ex - c_hraw.ex), tag=f"{tag}.byp_eq")
        sp_vec.zero((Z.Ex.const(1) - act_v) * c_rsp.ex, tag=f"{tag}.rsp_zoff")
        sp_vec.zero((Z.Ex.const(1) - act_v) * c_rsm.ex, tag=f"{tag}.rsm_zoff")
    sp_vec.zero(act_v * (c_rsp.ex - (Z.Ex.const(RMS_TOL_CAP) + Z.Ex.const(RMS_DIV) * c_xout.ex - c_rprod.ex * c_gamma.ex)), tag=f"{tag}.enc_p")
    sp_vec.zero(act_v * (c_rsm.ex - (Z.Ex.const(RMS_TOL_CAP) - Z.Ex.const(RMS_DIV) * c_xout.ex + c_rprod.ex * c_gamma.ex)), tag=f"{tag}.enc_m")
    range_check(cir, sp_vec, f"{tag}.rsp", c_rsp, rsp_2d.reshape(-1), N_LIMBS_U28)
    range_check(cir, sp_vec, f"{tag}.rsm", c_rsm, rsm_2d.reshape(-1), N_LIMBS_U28)


def add_gemm_tiles_check(
    ctx: G.Ctx,
    cir: Z.Circuit,
    *,
    name: str,
    n_items: int,
    t_o: int,
    k_tile: int,
    w_tiles_3d: np.ndarray,      # (n_items, t_o, k_tile) int64
    sp_x,                        # [("s", sx_bits), ("k", k_bits)], content = n_items * k_tile
    c_x,                         # signed input column on sp_x
    c_xabs,                      # unsigned abs column on sp_x
    x_2d: np.ndarray,            # (n_items, k_tile) int64
    y_obs_2d: np.ndarray | None, # (n_items, t_o) int64 (if None, returns `(sp_mac, sp_row, c_w, c_cen, c_adot)` without y_obs box)
    v_alpha_row,                 # Phase-10 power vector over n_items * t_o
    x_lsb_floor: int = 0,        # exact +0.5-LSB input quantization floor (`64` when divided by `2^7 = 128`)
):
    """Verify `n_items` `(t_o × k_tile)` GEMMs with zero-wrap `/ 1024` division and tight `R32` box radius."""
    o_bits = (t_o - 1).bit_length()
    k_bits = (k_tile - 1).bit_length()
    sx_bits = sp_x.axes[0][1]
    s_mac_bits = safe_grid_s_bits(n_items, t_o * k_tile, min_s_bits=sx_bits)
    s_row_bits = safe_grid_s_bits(n_items, t_o, min_s_bits=sx_bits)
    sp_mac = ctx.space(f"{name}.mac", [("s", s_mac_bits), ("o", o_bits), ("k", k_bits)], padded=False, content=n_items * t_o * k_tile)
    sp_row = ctx.space(f"{name}.row", [("s", s_row_bits), ("o", o_bits)], padded=False, content=n_items * t_o)

    c_w, _c_wsgn, c_wabs = add_signed_i14_col(cir, sp_mac, "w", w_tiles_3d.reshape(-1))

    cen_raw = np.einsum("sok,sk->so", w_tiles_3d.astype(np.int64), x_2d.astype(np.int64))
    adot_raw = np.einsum("sok,sk->so", np.abs(w_tiles_3d.astype(np.int64)), np.abs(x_2d.astype(np.int64)) + int(x_lsb_floor))
    cen_q = (cen_raw // 1024).astype(np.int64)
    cen_rem = (cen_raw - 1024 * cen_q).astype(np.int64)
    adot_q = (adot_raw // 1024).astype(np.int64)
    adot_rem = (adot_raw - 1024 * adot_q).astype(np.int64)
    CEN_BIAS = 1 << 40
    cen_qb = cen_q + CEN_BIAS

    c_craw = sp_row.col("craw", cen_raw.reshape(-1), phase=1)
    c_araw = sp_row.col("araw", adot_raw.reshape(-1), phase=1)
    c_cen = sp_row.col("cen", cen_q.reshape(-1), phase=1)
    c_cenb = sp_row.col("cenb", cen_qb.reshape(-1), phase=1)
    c_crem = sp_row.col("crem", cen_rem.reshape(-1), phase=1)
    c_adot = sp_row.col("adot", adot_q.reshape(-1), phase=1)
    c_arem = sp_row.col("arem", adot_rem.reshape(-1), phase=1)

    sp_row.zero(c_craw.ex - (Z.Ex.const(1024) * c_cen.ex + c_crem.ex), tag=f"{name}.c_div1024")
    sp_row.zero(c_araw.ex - (Z.Ex.const(1024) * c_adot.ex + c_arem.ex), tag=f"{name}.a_div1024")
    sp_row.zero(c_cenb.ex - (c_cen.ex + Z.Ex.const(CEN_BIAS % P)), tag=f"{name}.cen_bias")
    range_check_exact_bits(cir, sp_row, f"{name}.crem", c_crem, cen_rem.reshape(-1), 10)
    range_check_exact_bits(cir, sp_row, f"{name}.arem", c_arem, adot_rem.reshape(-1), 10)
    range_check_exact_bits(cir, sp_row, f"{name}.cenb", c_cenb, cen_qb.reshape(-1), 42)
    range_check_exact_bits(cir, sp_row, f"{name}.adot", c_adot, adot_q.reshape(-1), 42)

    s_vars_m = sp_mac.vars("s")
    o_vars_m = sp_mac.vars("o")
    k_vars_m = sp_mac.vars("k")
    x_vmap = k_vars_m + s_vars_m[:min(len(s_vars_m), sx_bits)] + [("const", 0)] * max(0, sx_bits - len(s_vars_m))
    row_vmap = o_vars_m + s_vars_m[:min(len(s_vars_m), s_row_bits)] + [("const", 0)] * max(0, s_row_bits - len(s_vars_m))
    arow_vmap = o_vars_m + s_vars_m + [("const", 0)] * (v_alpha_row.nbits - o_bits - len(s_vars_m))
    arow_ex = Z.Ex.atom(Z.View(v_alpha_row, varmap=arow_vmap))

    cir.sumzero(
        sp_mac.nv,
        sp_mac.sel() * arow_ex * (
            c_w.ex * Z.Ex.atom(Z.View(c_x.vec, varmap=x_vmap))
            - sp_mac.ind(k=0) * Z.Ex.atom(Z.View(c_craw.vec, varmap=row_vmap))
        ),
        eq_vars=(), tag=f"{name}.dot_fold",
    )
    xabs_fold_ex = Z.Ex.atom(Z.View(c_xabs.vec, varmap=x_vmap))
    if x_lsb_floor:
        xabs_fold_ex = xabs_fold_ex + Z.Ex.const(int(x_lsb_floor))
    cir.sumzero(
        sp_mac.nv,
        sp_mac.sel() * arow_ex * (
            c_wabs.ex * xabs_fold_ex
            - sp_mac.ind(k=0) * Z.Ex.atom(Z.View(c_araw.vec, varmap=row_vmap))
        ),
        eq_vars=(), tag=f"{name}.adot_fold",
    )

    c_yobs = None
    if y_obs_2d is not None:
        from ..runtime.full_witness import gemm_certified_radius
        rad_shift = 7 if k_tile >= 1024 else 5
        rad_div = 1 << rad_shift
        rad_add = 64 if k_tile >= 1024 else 512
        y_f = np.asarray(y_obs_2d, dtype=np.int64).reshape(-1)
        rad_2d = np.stack([gemm_certified_radius(w_tiles_3d[s], x_2d[s]) for s in range(n_items)], axis=0)
        rad_f = rad_2d.reshape(-1)
        rq_f = adot_q.reshape(-1) >> rad_shift
        rrem_f = adot_q.reshape(-1) & (rad_div - 1)
        rcap_sl = (rq_f + rad_add) - rad_f
        sp_f = rad_f + y_f - cen_q.reshape(-1)
        sm_f = rad_f - y_f + cen_q.reshape(-1)
        if not Z.FORCE and (int(sp_f.min()) < 0 or int(sm_f.min()) < 0 or int(rcap_sl.min()) < 0):
            raise Z.ProofError(
                f"{name}: GEMM certified box violated (min sp={int(sp_f.min())}, sm={int(sm_f.min())})"
            )
        c_yobs = sp_row.col("yobs", y_f, phase=1)
        c_rad = sp_row.col("rad", rad_f, phase=1)
        c_rq = sp_row.col("rq", rq_f, phase=1)
        c_rrem = sp_row.col("rrem", rrem_f, phase=1)
        c_rcsl = sp_row.col("rcsl", rcap_sl, phase=1)
        c_sp = sp_row.col("sp", sp_f, phase=1)
        c_sm = sp_row.col("sm", sm_f, phase=1)
        sp_row.zero(c_adot.ex - (Z.Ex.const(rad_div) * c_rq.ex + c_rrem.ex), tag=f"{name}.rad_div32")
        sp_row.zero(c_rcsl.ex - (c_rq.ex + Z.Ex.const(rad_add) - c_rad.ex), tag=f"{name}.rad_cap")
        sp_row.zero(c_sp.ex - (c_rad.ex + c_yobs.ex - c_cen.ex), tag=f"{name}.box_p")
        sp_row.zero(c_sm.ex - (c_rad.ex - c_yobs.ex + c_cen.ex), tag=f"{name}.box_m")
        range_check_exact_bits(cir, sp_row, f"{name}.rrem", c_rrem, rrem_f, rad_shift)
        range_check(cir, sp_row, f"{name}.rq", c_rq, rq_f, N_LIMBS_U42)
        range_check(cir, sp_row, f"{name}.rad", c_rad, rad_f, N_LIMBS_U42)
        range_check(cir, sp_row, f"{name}.rcsl", c_rcsl, rcap_sl, N_LIMBS_U42)
        range_check(cir, sp_row, f"{name}.sp", c_sp, sp_f, N_LIMBS_U42)
        range_check(cir, sp_row, f"{name}.sm", c_sm, sm_f, N_LIMBS_U42)

    return sp_mac, sp_row, c_w, c_yobs, c_cen, c_adot, cen_q, adot_q


def add_pow2_u5_col(sp, tag: str, delta_1d: np.ndarray, delta_ex: Z.Ex):
    """Decompose `0 <= delta < 32` into 5 bits and build exact `pw2 = 2^delta in [1, 2^31]` (deg <= 2!)."""
    d = np.asarray(delta_1d, dtype=np.int64).reshape(-1)
    if not Z.FORCE and d.size and (int(d.min()) < 0 or int(d.max()) > 31):
        raise Z.ProofError(f"{tag}: exponent delta [{int(d.min())}, {int(d.max())}] outside [0, 31]")
    d_cl = np.clip(d, 0, 31)
    bits_i64 = [((d_cl >> k) & 1).astype(np.int64) for k in range(5)]
    bcols = []
    for k, bv in enumerate(bits_i64):
        bc = sp.col(f"{tag}.b{k}", bv.astype(np.uint8), phase=1)
        sp.zero(bc.ex * (bc.ex - Z.Ex.const(1)), tag=f"{tag}.b{k}_bool")
        bcols.append(bc)
    sp.zero(
        delta_ex - sum((Z.Ex.const(1 << k) * bcols[k].ex for k in range(5)), Z.Ex.const(0)),
        tag=f"{tag}.bits_eq",
    )
    p01 = (1 + bits_i64[0]) * (1 + 3 * bits_i64[1])
    p23 = (1 + 15 * bits_i64[2]) * (1 + 255 * bits_i64[3])
    p03 = p01 * p23
    pw2 = p03 * (1 + 65535 * bits_i64[4])
    c_p01 = sp.col(f"{tag}.p01", p01, phase=1)
    c_p23 = sp.col(f"{tag}.p23", p23, phase=1)
    c_p03 = sp.col(f"{tag}.p03", p03, phase=1)
    c_pw2 = sp.col(f"{tag}.pw2", pw2, phase=1)
    sp.zero(c_p01.ex - (Z.Ex.const(1) + bcols[0].ex) * (Z.Ex.const(1) + Z.Ex.const(3) * bcols[1].ex), tag=f"{tag}.p01")
    sp.zero(c_p23.ex - (Z.Ex.const(1) + Z.Ex.const(15) * bcols[2].ex) * (Z.Ex.const(1) + Z.Ex.const(255) * bcols[3].ex), tag=f"{tag}.p23")
    sp.zero(c_p03.ex - c_p01.ex * c_p23.ex, tag=f"{tag}.p03")
    sp.zero(c_pw2.ex - c_p03.ex * (Z.Ex.const(1) + Z.Ex.const(65535) * bcols[4].ex), tag=f"{tag}.pw2")
    return pw2, c_pw2


def add_dyadic_pair_eq(
    cir: Z.Circuit,
    *,
    tag: str,
    sp_slot,
    sp_row,                  # [("s", s_row_bits), ("o", o_bits)]
    e_a_1d: np.ndarray,      # signed or biased exponent of `a` (same bias as `e_b`!)
    e_b_1d: np.ndarray,      # signed or biased exponent of `b`
    e_a_ex: Z.Ex,            # on sp_slot
    e_b_ex: Z.Ex,            # on sp_slot
    c_a,                     # on sp_row
    a_2d: np.ndarray,        # (n_items, slice_w) int64
    c_b,                     # on sp_row
    b_2d: np.ndarray,        # (n_items, slice_w) int64
    tol_a: int = 64,
    tol_b: int = 64,
):
    """Enforce `a / 2^{e_a} ≈ b / 2^{e_b}` via exact power-of-two rescaling `m_a * a ≈ m_b * b`."""
    ea = np.asarray(e_a_1d, dtype=np.int64).reshape(-1)
    eb = np.asarray(e_b_1d, dtype=np.int64).reshape(-1)
    etop = np.maximum(ea, eb)
    da = etop - ea
    db = etop - eb
    c_etop = sp_slot.col(f"{tag}.etop", etop, phase=1)
    c_da = sp_slot.col(f"{tag}.da", da, phase=1)
    c_db = sp_slot.col(f"{tag}.db", db, phase=1)
    sp_slot.zero(c_da.ex - (c_etop.ex - e_a_ex), tag=f"{tag}.da_eq")
    sp_slot.zero(c_db.ex - (c_etop.ex - e_b_ex), tag=f"{tag}.db_eq")
    sp_slot.zero(c_da.ex * c_db.ex, tag=f"{tag}.min_zero")
    ma, c_ma = add_pow2_u5_col(sp_slot, f"{tag}.ma", da, c_da.ex)
    mb, c_mb = add_pow2_u5_col(sp_slot, f"{tag}.mb", db, c_db.ex)

    s_vars = sp_row.vars("s")
    slot_vmap = s_vars[:min(len(s_vars), sp_slot.nv)] + [("const", 0)] * max(0, sp_slot.nv - len(s_vars))
    ma_r = Z.Ex.atom(Z.View(c_ma.vec, varmap=slot_vmap))
    mb_r = Z.Ex.atom(Z.View(c_mb.vec, varmap=slot_vmap))

    tol_2d = (tol_a * ma + tol_b * mb)[:, None]
    err_2d = ma[:, None] * a_2d - mb[:, None] * b_2d
    sp_v = (tol_2d + err_2d).reshape(-1)
    sm_v = (tol_2d - err_2d).reshape(-1)
    if not Z.FORCE and (int(sp_v.min()) < 0 or int(sm_v.min()) < 0):
        raise Z.ProofError(f"{tag}: dyadic pair mismatch (min sp={int(sp_v.min())}, sm={int(sm_v.min())})")
    c_sp = sp_row.col(f"{tag}.sp", sp_v, phase=1)
    c_sm = sp_row.col(f"{tag}.sm", sm_v, phase=1)
    tol_ex = Z.Ex.const(tol_a) * ma_r + Z.Ex.const(tol_b) * mb_r
    sp_row.zero(c_sp.ex - (tol_ex + ma_r * c_a.ex - mb_r * c_b.ex), tag=f"{tag}.p")
    sp_row.zero(c_sm.ex - (tol_ex - ma_r * c_a.ex + mb_r * c_b.ex), tag=f"{tag}.m")
    range_check(cir, sp_row, f"{tag}.sp", c_sp, sp_v, N_LIMBS_U49)
    range_check(cir, sp_row, f"{tag}.sm", c_sm, sm_v, N_LIMBS_U49)


def add_dyadic_triple_residual(
    cir: Z.Circuit,
    *,
    tag: str,
    sp_slot,
    sp_row,
    e_nxt_1d: np.ndarray,
    e_cur_1d: np.ndarray,
    e_y_1d: np.ndarray,
    e_nxt_ex: Z.Ex,
    e_cur_ex: Z.Ex,
    e_y_ex: Z.Ex,
    c_hnxt,
    hnxt_2d: np.ndarray,
    c_hcur,
    hcur_2d: np.ndarray,
    c_y,
    y_2d: np.ndarray,
    tol_h: int = 96,
    tol_y: int = 16,
):
    """Enforce residual transition `h_next / 2^{e_nxt} ≈ h_cur / 2^{e_cur} + y / 2^{e_y}` across `sp_row`!"""
    en = np.asarray(e_nxt_1d, dtype=np.int64).reshape(-1)
    ec = np.asarray(e_cur_1d, dtype=np.int64).reshape(-1)
    ey = np.asarray(e_y_1d, dtype=np.int64).reshape(-1)
    etop = np.maximum(np.maximum(en, ec), ey)
    dn = etop - en
    dc = etop - ec
    dy = etop - ey
    dnc = dn * dc

    c_etop = sp_slot.col(f"{tag}.etop", etop, phase=1)
    c_dn = sp_slot.col(f"{tag}.dn", dn, phase=1)
    c_dc = sp_slot.col(f"{tag}.dc", dc, phase=1)
    c_dy = sp_slot.col(f"{tag}.dy", dy, phase=1)
    c_dnc = sp_slot.col(f"{tag}.dnc", dnc, phase=1)
    sp_slot.zero(c_dn.ex - (c_etop.ex - e_nxt_ex), tag=f"{tag}.dn_eq")
    sp_slot.zero(c_dc.ex - (c_etop.ex - e_cur_ex), tag=f"{tag}.dc_eq")
    sp_slot.zero(c_dy.ex - (c_etop.ex - e_y_ex), tag=f"{tag}.dy_eq")
    sp_slot.zero(c_dnc.ex - c_dn.ex * c_dc.ex, tag=f"{tag}.dnc_eq")
    sp_slot.zero(c_dnc.ex * c_dy.ex, tag=f"{tag}.min_zero")

    mn, c_mn = add_pow2_u5_col(sp_slot, f"{tag}.mn", dn, c_dn.ex)
    mc, c_mc = add_pow2_u5_col(sp_slot, f"{tag}.mc", dc, c_dc.ex)
    my, c_my = add_pow2_u5_col(sp_slot, f"{tag}.my", dy, c_dy.ex)

    s_vars = sp_row.vars("s")
    slot_vmap = s_vars[:min(len(s_vars), sp_slot.nv)] + [("const", 0)] * max(0, sp_slot.nv - len(s_vars))
    mn_r = Z.Ex.atom(Z.View(c_mn.vec, varmap=slot_vmap))
    mc_r = Z.Ex.atom(Z.View(c_mc.vec, varmap=slot_vmap))
    my_r = Z.Ex.atom(Z.View(c_my.vec, varmap=slot_vmap))

    tol_2d = (tol_h * (mn + mc) + tol_y * my)[:, None]
    err_2d = mn[:, None] * hnxt_2d - (mc[:, None] * hcur_2d + my[:, None] * y_2d)
    sp_v = (tol_2d + err_2d).reshape(-1)
    sm_v = (tol_2d - err_2d).reshape(-1)
    if not Z.FORCE and (int(sp_v.min()) < 0 or int(sm_v.min()) < 0):
        raise Z.ProofError(
            f"{tag}: residual conservation violated (min sp={int(sp_v.min())}, sm={int(sm_v.min())})"
        )
    c_sp = sp_row.col(f"{tag}.sp", sp_v, phase=1)
    c_sm = sp_row.col(f"{tag}.sm", sm_v, phase=1)
    tol_ex = Z.Ex.const(tol_h) * (mn_r + mc_r) + Z.Ex.const(tol_y) * my_r
    rhs_ex = mc_r * c_hcur.ex + my_r * c_y.ex
    sp_row.zero(c_sp.ex - (tol_ex + mn_r * c_hnxt.ex - rhs_ex), tag=f"{tag}.p")
    sp_row.zero(c_sm.ex - (tol_ex - mn_r * c_hnxt.ex + rhs_ex), tag=f"{tag}.m")
    range_check(cir, sp_row, f"{tag}.sp", c_sp, sp_v, N_LIMBS_U49)
    range_check(cir, sp_row, f"{tag}.sm", c_sm, sm_v, N_LIMBS_U49)


def add_canonical_dyadic_scale_check(
    cir: Z.Circuit,
    *,
    tag: str,
    n_items: int,
    sp_slot,
    sp_vec,
    slot_vmap_on_vec: list,
    ind0_on_vec: Z.Ex,
    abs_ex_on_vec: Z.Ex,
    abs_2d: np.ndarray,
    e_b_1d: np.ndarray,
    e_b_ex: Z.Ex,
    e_min_b: int,
    e_max_b: int,
    min_canonical_mag: int,
    v_alpha_item,
    coord_bounds: list[tuple[str, Z.Ex, np.ndarray, Z.Ex, np.ndarray, int]] | None = None,
    c_gate=None,
    gate_1d: np.ndarray | None = None,
    enforce_vec_max_mag: int | None = None,
):
    """Enforce unique two-sided canonical dyadic exponent `e_b` on `(abs_2d, e_b_1d)`:
      1. `e_min_b <= e_b <= e_max_b`;
      2. Every coordinate satisfies `|vec[s, j]| <= max_mag` (`2 * min_canonical_mag > max_mag`,
         enforced either via `add_signed_i14_col(..., max_abs_bits=13)` on `sp_vec` or via
         `enforce_vec_max_mag` when gated by `c_gate`);
      3. A 1-hot witnessed index `j*[s]` strictly inside active coordinates (`0 <= coord[s, j*] < bound[s]`)
         extracts `peak_abs[s] = |vec[s, j*]|`;
      4. Either `e_b[s] == e_max_b` (`is_ceil == 1`) OR `peak_abs[s] >= min_canonical_mag` (`is_ceil == 0`),
         making the canonical exponent strictly unique (`6144 * 2^{-12}` vs `12288 * 2^{-13}` and
         `4096 * 2^{-12}` vs `2048 * 2^{-11}` are BOTH excluded)."""
    ab = np.asarray(abs_2d, dtype=np.int64).reshape(n_items, -1)
    vec_len = ab.shape[1]
    eb = np.asarray(e_b_1d, dtype=np.int64).reshape(n_items)
    g = np.ones(n_items, dtype=np.int64) if gate_1d is None else np.asarray(gate_1d, dtype=np.int64).reshape(n_items)

    valid_mask = np.ones((n_items, vec_len), dtype=bool)
    if coord_bounds:
        for _nm, _cex, cgrid_2d, _bex, b_1d, _mb in coord_bounds:
            cg = np.asarray(cgrid_2d, dtype=np.int64).reshape(n_items, vec_len)
            bv = np.asarray(b_1d, dtype=np.int64).reshape(n_items, 1)
            valid_mask &= (cg >= 0) & (cg < bv)

    j_star = np.zeros(n_items, dtype=np.int64)
    for s in range(n_items):
        masked = np.where(valid_mask[s], ab[s], -1)
        j_star[s] = int(np.argmax(masked))

    sel_2d = np.zeros((n_items, vec_len), dtype=np.uint8)
    sel_2d[np.arange(n_items), j_star] = 1
    peak_abs = ab[np.arange(n_items), j_star]

    c_sel = sp_vec.col(f"{tag}.sel", sel_2d.reshape(-1), phase=1)
    sp_vec.zero(c_sel.ex * (c_sel.ex - Z.Ex.const(1)), tag=f"{tag}.sel_bool")

    alpha_vmap = slot_vmap_on_vec[:min(len(slot_vmap_on_vec), v_alpha_item.nbits)] + [("const", 0)] * max(0, v_alpha_item.nbits - len(slot_vmap_on_vec))
    slot_vmap = slot_vmap_on_vec[:min(len(slot_vmap_on_vec), sp_slot.nv)] + [("const", 0)] * max(0, sp_slot.nv - len(slot_vmap_on_vec))
    alpha_ex = Z.Ex.atom(Z.View(v_alpha_item, varmap=alpha_vmap))

    if enforce_vec_max_mag is not None:
        ub_2d = np.where(g[:, None] == 1, enforce_vec_max_mag - ab, 0).astype(np.int64)
        if not Z.FORCE and int(ub_2d.min()) < 0:
            raise Z.ProofError(f"{tag}: coordinate magnitude exceeds canonical ceiling {enforce_vec_max_mag}")
        c_ub = sp_vec.col(f"{tag}.ub", ub_2d.reshape(-1), phase=1)
        if c_gate is None:
            sp_vec.zero(c_ub.ex - (Z.Ex.const(enforce_vec_max_mag) - abs_ex_on_vec), tag=f"{tag}.ub_eq")
        else:
            g_on_vec = Z.Ex.atom(Z.View(c_gate.vec, varmap=slot_vmap))
            sp_vec.zero(c_ub.ex - g_on_vec * (Z.Ex.const(enforce_vec_max_mag) - abs_ex_on_vec), tag=f"{tag}.ub_eq")
        range_check(cir, sp_vec, f"{tag}.ub", c_ub, ub_2d.reshape(-1), N_LIMBS_U14)

    cir.sumzero(
        sp_vec.nv,
        sp_vec.sel() * alpha_ex * (c_sel.ex - ind0_on_vec),
        eq_vars=(), tag=f"{tag}.sel_sum1",
    )

    c_peak = sp_slot.col(f"{tag}.peak", peak_abs, phase=1)
    cir.sumzero(
        sp_vec.nv,
        sp_vec.sel() * alpha_ex * (
            c_sel.ex * abs_ex_on_vec - ind0_on_vec * Z.Ex.atom(Z.View(c_peak.vec, varmap=slot_vmap))
        ),
        eq_vars=(), tag=f"{tag}.peak_eq",
    )

    if coord_bounds:
        for nm, coord_ex, cgrid_2d, bound_ex, bound_1d, max_bits in coord_bounds:
            cg = np.asarray(cgrid_2d, dtype=np.int64).reshape(n_items, vec_len)
            bv = np.asarray(bound_1d, dtype=np.int64).reshape(n_items)
            c_at = cg[np.arange(n_items), j_star]
            c_sl = bv - 1 - c_at
            if not Z.FORCE and int(c_sl.min()) < 0:
                raise Z.ProofError(f"{tag}.{nm}: maximizer coordinate out of active bound")
            col_at = sp_slot.col(f"{tag}.{nm}", c_at, phase=1)
            col_sl = sp_slot.col(f"{tag}.{nm}_sl", c_sl, phase=1)
            cir.sumzero(
                sp_vec.nv,
                sp_vec.sel() * alpha_ex * (
                    c_sel.ex * coord_ex - ind0_on_vec * Z.Ex.atom(Z.View(col_at.vec, varmap=slot_vmap))
                ),
                eq_vars=(), tag=f"{tag}.{nm}_eq",
            )
            sp_slot.zero(col_sl.ex - (bound_ex - Z.Ex.const(1) - col_at.ex), tag=f"{tag}.{nm}_lt")
            range_check_exact_bits(cir, sp_slot, f"{tag}.{nm}_sl", col_sl, c_sl, max_bits)

    elo_sl = np.where(g == 1, eb - e_min_b, 0).astype(np.int64)
    ehi_sl = np.where(g == 1, e_max_b - eb, 0).astype(np.int64)
    is_ceil = np.where((g == 1) & (eb == e_max_b) & (peak_abs < min_canonical_mag), 1, 0).astype(np.uint8)
    peak_sl = np.where(
        g == 1,
        peak_abs + min_canonical_mag * is_ceil.astype(np.int64) - min_canonical_mag,
        0,
    ).astype(np.int64)
    if not Z.FORCE and (int(elo_sl.min()) < 0 or int(ehi_sl.min()) < 0 or int(peak_sl.min()) < 0):
        raise Z.ProofError(
            f"{tag}: non-canonical dyadic scale (eb={eb.tolist()}, peak={peak_abs.tolist()}, "
            f"elo_min={int(elo_sl.min())}, ehi_min={int(ehi_sl.min())}, psl_min={int(peak_sl.min())})"
        )

    c_elo = sp_slot.col(f"{tag}.elo", elo_sl, phase=1)
    c_ehi = sp_slot.col(f"{tag}.ehi", ehi_sl, phase=1)
    c_isc = sp_slot.col(f"{tag}.isc", is_ceil, phase=1)
    c_psl = sp_slot.col(f"{tag}.psl", peak_sl, phase=1)

    sp_slot.zero(c_isc.ex * (c_isc.ex - Z.Ex.const(1)), tag=f"{tag}.isc_bool")
    sp_slot.zero(c_isc.ex * c_ehi.ex, tag=f"{tag}.isc_ceil")
    if c_gate is None:
        sp_slot.zero(c_elo.ex - (e_b_ex - Z.Ex.const(e_min_b)), tag=f"{tag}.elo_eq")
        sp_slot.zero(c_ehi.ex - (Z.Ex.const(e_max_b) - e_b_ex), tag=f"{tag}.ehi_eq")
        sp_slot.zero(
            c_psl.ex - (c_peak.ex + Z.Ex.const(min_canonical_mag) * c_isc.ex - Z.Ex.const(min_canonical_mag)),
            tag=f"{tag}.psl_eq",
        )
    else:
        g_ex = c_gate.ex
        ng_ex = Z.Ex.const(1) - g_ex
        sp_slot.zero(ng_ex * c_isc.ex, tag=f"{tag}.isc_zoff")
        sp_slot.zero(c_elo.ex - g_ex * (e_b_ex - Z.Ex.const(e_min_b)), tag=f"{tag}.elo_eq")
        sp_slot.zero(c_ehi.ex - g_ex * (Z.Ex.const(e_max_b) - e_b_ex), tag=f"{tag}.ehi_eq")
        sp_slot.zero(
            c_psl.ex - g_ex * (c_peak.ex + Z.Ex.const(min_canonical_mag) * c_isc.ex - Z.Ex.const(min_canonical_mag)),
            tag=f"{tag}.psl_eq",
        )
    range_check_exact_bits(cir, sp_slot, f"{tag}.elo", c_elo, elo_sl, 7)
    range_check_exact_bits(cir, sp_slot, f"{tag}.ehi", c_ehi, ehi_sl, 7)
    range_check(cir, sp_slot, f"{tag}.psl", c_psl, peak_sl, N_LIMBS_U14)


def add_prefix_zero_pad_check(
    cir: Z.Circuit,
    sp_vec,
    *,
    tag: str,
    coord_ex: Z.Ex,
    coord_vals_1d: np.ndarray,
    bound_ex_on_vec: Z.Ex,
    bound_vals_1d: np.ndarray,
    max_bits: int,
    zero_cols: list[tuple[str, object]],
):
    """Verifier-enforced active-width indicator `is_act = (coord < bound)` on `sp_vec`, forcing
    `col == 0` on ALL padding suffix coordinates `coord >= bound` (`(1 - is_act) * col == 0`) so
    out-of-width padding coordinates can NEVER inflate `RMSNorm` squared norms or inner products."""
    cv = np.asarray(coord_vals_1d, dtype=np.int64).reshape(-1)
    bv = np.asarray(bound_vals_1d, dtype=np.int64).reshape(-1)
    is_act = (cv < bv).astype(np.uint8)
    act_sl = np.where(is_act == 1, bv - 1 - cv, cv - bv).astype(np.int64)
    if not Z.FORCE and int(act_sl.min()) < 0:
        raise Z.ProofError(f"{tag}: negative bidirectional active-width slack")
    c_act = sp_vec.col(f"{tag}.act", is_act, phase=1)
    c_sl = sp_vec.col(f"{tag}.sl", act_sl, phase=1)
    sp_vec.zero(c_act.ex * (c_act.ex - Z.Ex.const(1)), tag=f"{tag}.act_bool")
    sp_vec.zero(
        c_sl.ex - (
            c_act.ex * (bound_ex_on_vec - Z.Ex.const(1) - coord_ex)
            + (Z.Ex.const(1) - c_act.ex) * (coord_ex - bound_ex_on_vec)
        ),
        tag=f"{tag}.act_bidir",
    )
    range_check_exact_bits(cir, sp_vec, f"{tag}.sl", c_sl, act_sl, max_bits)
    inact_ex = Z.Ex.const(1) - c_act.ex
    for nm_c, col_c in zero_cols:
        if not Z.FORCE:
            vals_c = np.asarray(col_c.vec.vals).reshape(-1)[:len(is_act)]
            if np.any(vals_c[is_act == 0] != 0):
                raise Z.ProofError(f"{tag}.z_{nm_c}: non-zero value in padding suffix >= bound")
        sp_vec.zero(inact_ex * col_c.ex, tag=f"{tag}.z_{nm_c}")
    return c_act


