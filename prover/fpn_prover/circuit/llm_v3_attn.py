# SPDX-License-Identifier: Apache-2.0
"""Welded Full-Prefix Causal Attention, KV Producer, & `o_proj` Sublayer Compiler (`sp_attn_sub`).

For every stratified draw `s in [0, m_attn)` (50% Prefill Pool + 50% Decode Pool):
  1. Derives `(t_a, l_a, q_hd, tau_p, u_q, r_o)` in-circuit from `Public(spot_seed)` (`DRAW_DOM_ATTN`);
  2. Opens `State(t_a, l_a)` (`h_in_q`, `h_mid_q`, `o_attn_q`) & `State(tau_p, l_a)` (`h_in_p`)
     from Quadrant `(0, 0)`, `norm_leaf[2 * l_a]`, `rope_leaf[t_a]`, & `rope_leaf[tau_p]` from `model_id`,
     verifying positive-root `RMSNorm` -> `x_q` and `x_p`;
  3. Opens `W_q`, `W_k`, `W_v`, `W_o` tiles from `model_id`, verifies all 4 GEMMs, `QK-Norm`, and
     adjacent-pair `RoPE` producing `q_post_hd` and `k_post_hd`;
  4. Opens ALL `n_kv_pages_max` 16-token KV pages from Quadrant `(1, 0)`:
     - Verifies KV producer at `tau_p`: `K[tau_p] == k_post_hd` & `V[tau_p, u_q] ≈ W_v @ x_p`;
     - Evaluates 100% full-prefix `[0 .. t_a]` causal dot products `<q_post_hd, K[tau]>`, `exp14`
       weights, `Z_num`, native FlashAttention `softmax_lse` (`Z_num * exp14(lse - m_q) ≈ 2^28`),
       and weighted value sum `sum_tau w[tau] * V[tau] ≈ Z_num * o_attn_q`;
  5. Verifies the attention residual weld `h_mid_q[r_o] ≈ h_in_q[r_o] + (W_o @ o_attn_q)`!

Cross-family Dense hiding (ONE static `CircuitDesc` / `circuit_root` for Qwen3, Llama-3, Qwen2.5, Mistral):
  * `QK-Norm` is gated by the private boolean `has_qk_norm` (`CFG_LEAF` block 2 lane 7 + `norm_leaf[2l]`);
  * QKV bias: every q/k/v tile leaf carries `(eb_biased, pack4_i15(bias[t_o]))` in its spare salt-block
    words (`full_model_commit.W_BIAS_*`); `eb_biased == 0` <=> no bias (bias forced to `0`), otherwise the
    `q_raw` / `k_raw` / `V[tau_p]` slice checks enforce `y == W @ x + bias` under exact dyadic rescaling;
  * causal sliding window: `norm_leaf[2l]` metadata word `7` carries the private per-layer window length
    (`0` = full causal), and the key mask becomes `is_causal(tau) * is_in_win(tau)` with
    `t_a - tau < win` enforced by a range-checked bidirectional slack on BOTH `Z_num` / `softmax_lse` and
    the weighted `V` sum.
"""
from __future__ import annotations


import numpy as np

from ..backend import relation2 as R2
from ..backend.field import P
from . import dsl as G
from . import dsl as Z
from . import llm_v3_gadgets as LG
from . import poseidon2_merkle as P2M
from ..runtime import full_model_commit as FMC
from ..runtime import full_trace_commit as FTC
from ..runtime import full_witness as FW


def _view_p2_hdr(col, sp_p2, r_idx: int, s_vars: list[int]) -> Z.Ex:
    r_bits = sp_p2.axes[1][1]
    r_fix = [("const", (r_idx >> b) & 1) for b in range(r_bits)]
    return Z.Ex.atom(Z.View(col.vec, varmap=r_fix + s_vars))


def _add_is_nonzero(sp_slot, tag: str, val_ex: Z.Ex, val_1d: np.ndarray):
    """Unique boolean `nz == (val != 0)` via `(1 - nz) * val == 0`, `nz * (val * inv - 1) == 0`, `(1 - nz) * inv == 0`."""
    v = np.asarray(val_1d, dtype=np.int64).reshape(-1)
    nz = (v != 0).astype(np.uint8)
    inv = np.array([pow(int(x) % P, P - 2, P) if int(x) != 0 else 0 for x in v], dtype=np.uint64)
    c_nz = sp_slot.col(f"{tag}.nz", nz, phase=1)
    c_inv = sp_slot.col(f"{tag}.inv", inv, phase=1)
    sp_slot.zero(c_nz.ex * (c_nz.ex - Z.Ex.const(1)), tag=f"{tag}.nz_bool")
    sp_slot.zero((Z.Ex.const(1) - c_nz.ex) * val_ex, tag=f"{tag}.nz_zero")
    sp_slot.zero(c_nz.ex * (val_ex * c_inv.ex - Z.Ex.const(1)), tag=f"{tag}.nz_inv")
    sp_slot.zero((Z.Ex.const(1) - c_nz.ex) * c_inv.ex, tag=f"{tag}.inv_zoff")
    return c_nz, nz


def _slot_view_on_row(c_slot, sp_row, n_slot_vars: int) -> Z.Ex:
    s_vars = sp_row.vars("s")
    vmap = s_vars[:min(len(s_vars), n_slot_vars)] + [("const", 0)] * max(0, n_slot_vars - len(s_vars))
    return Z.Ex.atom(Z.View(c_slot.vec, varmap=vmap))


def LG_dyadic_round(b, e_b: int, e_a: int) -> np.ndarray:
    """`round(b * 2^{e_a - e_b})` (half away from zero) for integer vectors."""
    b = np.asarray(b, dtype=np.int64)
    if e_a >= e_b:
        return b << (e_a - e_b)
    sh = e_b - e_a
    return np.sign(b) * ((np.abs(b) + (1 << (sh - 1))) >> sh)


def _add_dyadic_pair_bias_eq(
    cir: Z.Circuit,
    *,
    tag: str,
    sp_slot,
    sp_row,                  # [("s", s_row_bits), ("o", o_bits)]
    e_a_1d: np.ndarray, e_b_1d: np.ndarray, e_cw_1d: np.ndarray, hb_1d: np.ndarray,
    e_a_ex: Z.Ex, e_b_ex: Z.Ex, e_cw_ex: Z.Ex, c_hb,
    c_a, a_2d: np.ndarray, c_b, b_2d: np.ndarray, c_c, c_2d: np.ndarray,
    tol_a: int, tol_b: int, tol_c: int = 2,
):
    """Enforce `a / 2^{e_a} ≈ b / 2^{e_b} + c / 2^{e_c}` (`c` = committed bias slice at leaf exponent `e_c`).

    `e_cw` is the raw leaf word (`0` <=> no bias); the effective bias exponent is `e_cw + (1 - hb) * e_b`, so a
    bias-free tile (`hb == 0`, `c == 0` enforced) reduces EXACTLY to `add_dyadic_pair_eq(tol_a, tol_b)`!"""
    ea = np.asarray(e_a_1d, dtype=np.int64).reshape(-1)
    eb = np.asarray(e_b_1d, dtype=np.int64).reshape(-1)
    ecw = np.asarray(e_cw_1d, dtype=np.int64).reshape(-1)
    hb = np.asarray(hb_1d, dtype=np.int64).reshape(-1)
    ece = ecw + (1 - hb) * eb
    etop = np.maximum(np.maximum(ea, eb), ece)
    da, db, dc = etop - ea, etop - eb, etop - ece
    dab = da * db
    c_ece = sp_slot.col(f"{tag}.ece", ece, phase=1)
    c_etop = sp_slot.col(f"{tag}.etop", etop, phase=1)
    c_da = sp_slot.col(f"{tag}.da", da, phase=1)
    c_db = sp_slot.col(f"{tag}.db", db, phase=1)
    c_dc = sp_slot.col(f"{tag}.dc", dc, phase=1)
    c_dab = sp_slot.col(f"{tag}.dab", dab, phase=1)
    sp_slot.zero(c_ece.ex - (e_cw_ex + (Z.Ex.const(1) - c_hb.ex) * e_b_ex), tag=f"{tag}.ece_eq")
    sp_slot.zero(c_da.ex - (c_etop.ex - e_a_ex), tag=f"{tag}.da_eq")
    sp_slot.zero(c_db.ex - (c_etop.ex - e_b_ex), tag=f"{tag}.db_eq")
    sp_slot.zero(c_dc.ex - (c_etop.ex - c_ece.ex), tag=f"{tag}.dc_eq")
    sp_slot.zero(c_dab.ex - c_da.ex * c_db.ex, tag=f"{tag}.dab_eq")
    sp_slot.zero(c_dab.ex * c_dc.ex, tag=f"{tag}.min_zero")
    ma, c_ma = LG.add_pow2_u5_col(sp_slot, f"{tag}.ma", da, c_da.ex)
    mb, c_mb = LG.add_pow2_u5_col(sp_slot, f"{tag}.mb", db, c_db.ex)
    mc, c_mc = LG.add_pow2_u5_col(sp_slot, f"{tag}.mc", dc, c_dc.ex)
    tolc = hb * mc
    c_tolc = sp_slot.col(f"{tag}.tolc", tolc, phase=1)
    sp_slot.zero(c_tolc.ex - c_hb.ex * c_mc.ex, tag=f"{tag}.tolc_eq")

    nsv = sp_slot.nv
    ma_r = _slot_view_on_row(c_ma, sp_row, nsv)
    mb_r = _slot_view_on_row(c_mb, sp_row, nsv)
    mc_r = _slot_view_on_row(c_mc, sp_row, nsv)
    tolc_r = _slot_view_on_row(c_tolc, sp_row, nsv)
    hb_r = _slot_view_on_row(c_hb, sp_row, nsv)
    sp_row.zero((Z.Ex.const(1) - hb_r) * c_c.ex, tag=f"{tag}.nobias_zero")

    tol_2d = (tol_a * ma + tol_b * mb + tol_c * tolc)[:, None]
    err_2d = ma[:, None] * np.asarray(a_2d, dtype=np.int64) - mb[:, None] * np.asarray(b_2d, dtype=np.int64) - mc[:, None] * np.asarray(c_2d, dtype=np.int64)
    sp_v = (tol_2d + err_2d).reshape(-1)
    sm_v = (tol_2d - err_2d).reshape(-1)
    if not Z.FORCE and (int(sp_v.min()) < 0 or int(sm_v.min()) < 0):
        raise Z.ProofError(f"{tag}: dyadic biased-GEMM mismatch (min sp={int(sp_v.min())}, sm={int(sm_v.min())})")
    c_sp = sp_row.col(f"{tag}.sp", sp_v, phase=1)
    c_sm = sp_row.col(f"{tag}.sm", sm_v, phase=1)
    tol_ex = Z.Ex.const(tol_a) * ma_r + Z.Ex.const(tol_b) * mb_r + Z.Ex.const(tol_c) * tolc_r
    rhs_ex = mb_r * c_b.ex + mc_r * c_c.ex
    sp_row.zero(c_sp.ex - (tol_ex + ma_r * c_a.ex - rhs_ex), tag=f"{tag}.p")
    sp_row.zero(c_sm.ex - (tol_ex - ma_r * c_a.ex + rhs_ex), tag=f"{tag}.m")
    LG.range_check(cir, sp_row, f"{tag}.sp", c_sp, sp_v, LG.N_LIMBS_U49)
    LG.range_check(cir, sp_row, f"{tag}.sm", c_sm, sm_v, LG.N_LIMBS_U49)


def _bind_bias_row_to_leaf(
    cir: Z.Circuit, *, tag: str, sp_slot, s_slot_vars: list[int], sp_row, t_o: int,
    bias_2d: np.ndarray, sp_p2, c_p2_msg: list, salt_blk_r: int, c_hb,
):
    """Add signed bias column on `sp_row` (`(s, o)`) and weld it 1-to-1 to the `pack4_i15` words
    `FMC.W_BIAS_PACK_LANE0 ..` of the tile leaf's salt block (injective: `|bias| < 2^14`); bias-free tiles
    (`hb == 0`) keep all-zero words (pre-C3 layout)."""
    c_b, _, _ = LG.add_signed_i14_col(cir, sp_row, f"{tag}.bias", np.asarray(bias_2d, dtype=np.int64).reshape(-1))
    o_bits = (t_o - 1).bit_length()
    s_row_bits = len(sp_row.vars("s"))
    s_ext = s_slot_vars + [("const", 0)] * max(0, s_row_bits - len(s_slot_vars))
    for w in range(t_o // 4):
        pk = Z.Ex.const(0)
        for j in range(4):
            o_v = 4 * w + j
            o_fix = [("const", (o_v >> b) & 1) for b in range(o_bits)]
            b_at = Z.Ex.atom(Z.View(c_b.vec, varmap=o_fix + s_ext[:s_row_bits]))
            pk = pk + Z.Ex.const((1 << (15 * j)) % P) * (b_at + Z.Ex.const(P2M.PACK_BIAS))
        word_ex = _view_p2_hdr(c_p2_msg[FMC.W_BIAS_PACK_LANE0 + w], sp_p2, salt_blk_r, s_slot_vars)
        sp_slot.zero(word_ex - c_hb.ex * pk, tag=f"{tag}.bias_pack{w}")
    return c_b


LSE_SINK_TOL = 32     # natural-log Q8 units (0.125 nat): FA `s_aux` lse_tot vs in-circuit lse_keys + delta8(sink)


class _FlatMacSpace:
    def __init__(self, sp_m3):
        self.nv = sp_m3.nv
        self._sp = sp_m3
    def sel(self):
        return self._sp.sel()
    def vars(self, ax):
        return (self._sp.vars("k") + self._sp.vars("o")) if ax == "k" else self._sp.vars("s")
    def ind(self, **kw):
        return self._sp.ind(o=0, k=0)


def _open_unified_layer(ctx, cir, *, env, wit, sp_a, s_a_vars, c_la, pub_model_id, p2_B):
    """Open the private per-layer descriptor `DOM_MOE_LAYER[l_a]` (index, layer bound) and return a field accessor
    `lf(name) -> Ex` on `sp_a`."""
    mc = wit.unified["mc"]
    menv = env.menv
    m_at = env.m_attn
    s_bits = sp_a.axes[0][1]
    la = [int(x) for x in wit.attn_l]
    lay_w = np.stack([mc.layer_leaf_words(l).reshape(FMC.MOE_N_LAYER_BLOCKS, 8) for l in la])
    lay_o = [mc.tree.open(mc.lmeta_base + l) for l in la]
    sp_ly, _, c_ly, _, c_ly_i, ly_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2lay", n_items=m_at, n_sponge_blocks=FMC.MOE_N_LAYER_BLOCKS, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=lay_w, siblings_3d=np.stack([o[0] for o in lay_o]),
        dir_bits_2d=np.stack([o[1] for o in lay_o]), domain_sponge=FMC.DOM_MOE_LAYER, min_s_bits=s_bits, B=p2_B)
    lmeta_base = menv.cfg_leaf_idx - env.max_layers

    def _lf(nm):
        blk, lane = FMC.MOE_LAYER_FIELD_POS[nm]
        return _view_p2_hdr(c_ly[lane], sp_ly, blk, s_a_vars)

    sp_a.zero(_view_p2_hdr(c_ly_i, sp_ly, ly_ml, s_a_vars) - (Z.Ex.const(lmeta_base) + c_la.ex), tag="atn.lay_iacc")
    sp_a.zero(_lf("leaf_idx") - (Z.Ex.const(lmeta_base) + c_la.ex), tag="atn.lay_h0")
    sp_a.zero(_lf("layer") - c_la.ex, tag="atn.lay_l")
    return _lf


def _compile_unified_sinks(ctx, cir, *, env, wit, lf, sp_a, s_a_vars, v_aa, v_arow, c_la, c_qhd, c_lsek, lsek_1d,
                           cfg_cols, pub_model_id, p10_fillers, v_pw_blk, v_pw_lane, ch_lane, p2_B):
    """Unified mode: (when `has_sink == 1`) open the committed per-head sink vector `VK_SINKS[l_a]` from
    `Public(model_id)` (via the private layer descriptor accessor `lf`), extract the drawn head's sink logit `sink8`
    (natural-log Q8) and constrain `r14 = round(2^14 sigmoid((lse_keys8 - sink8) / 256))` and
    `lse_tot8 = lse_keys8 + delta8` via `llm_v3_moe.add_attention_sink_lse_term` (`r14 = 2^14` exactly when
    `has_sink == 0`).  Returns `(c_r14, r14, c_hs, hs, c_lse_tot8, lse_tot8)`: the attention output must equal the
    key-normalised value sum rescaled by `r14 / 2^14`, and `lse_tot8` is FlashAttention's `s_aux` `softmax_lse`."""
    from . import llm_v3_moe as MOE
    mc = wit.unified["mc"]
    menv = env.menv
    m_at = env.m_attn
    kt, t_o = menv.k_tile, menv.t_o
    k_bits = (kt - 1).bit_length()
    o_bits = (t_o - 1).bit_length()
    n_vw = menv.n_vec_data_blocks
    one = Z.Ex.const(1)
    s_bits = sp_a.axes[0][1]
    la = [int(x) for x in wit.attn_l]
    qh = [int(x) for x in wit.attn_q_hd]
    _lf = lf
    hs = np.array([mc.layer_meta[l]["has_sink"] for l in la], dtype=np.int64)
    svi = np.array([mc.layer_meta[l]["sinks_vec_idx"] for l in la], dtype=np.int64)
    c_hs = sp_a.col("uni.has_sink", hs, phase=1)
    c_svi = sp_a.col("uni.sink_vi", svi, phase=1)
    sp_a.zero(c_hs.ex - _lf("has_sink"), tag="atn.lay_hs")
    sp_a.zero(c_svi.ex - _lf("sinks_vec_idx"), tag="atn.lay_svi")
    sp_a.zero(c_hs.ex * (c_hs.ex - one), tag="atn.hs_bool")
    # (b) vector leaf: VK_SINKS[l_a] (has_sink) or the final-norm vector (never pinned, value unused)
    fin_vi = int(mc.cfg_vals["final_norm_vec_idx"])
    c_fvi = sp_a.col("uni.fin_vi", np.full(m_at, fin_vi, dtype=np.int64), phase=1)
    blk, lane = FMC.moe_cfg_field_pos(menv, "final_norm_vec_idx")
    LG.bind_scalar_from_space(cir, dst_sp=sp_a, dst_col=c_fvi, src_vec=cfg_cols[lane].vec, src_offset=blk,
                              tag="atn.cfg_finvi")
    vi = np.where(hs == 1, svi, fin_vi).astype(np.int64)
    c_vi = sp_a.col("uni.vi", vi, phase=1)
    sp_a.zero(c_vi.ex - (c_hs.ex * c_svi.ex + (one - c_hs.ex) * c_fvi.ex), tag="atn.vi_eq")
    v_open = [mc.open_vec(int(v)) for v in vi]
    v_w = np.stack([o["words"].reshape(n_vw + 2, 8) for o in v_open])
    sp_pv, _, c_pv, _, c_pv_i, pv_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2sink", n_items=m_at, n_sponge_blocks=n_vw + 2, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=v_w, siblings_3d=np.stack([o["siblings"] for o in v_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in v_open]), domain_sponge=FMC.DOM_VEC, min_s_bits=s_bits, B=p2_B)
    sp_a.zero(_view_p2_hdr(c_pv_i, sp_pv, pv_ml, s_a_vars) - c_vi.ex, tag="atn.sk_iacc")
    sp_a.zero(_view_p2_hdr(c_pv[0], sp_pv, n_vw, s_a_vars) - c_vi.ex, tag="atn.sk_h0")
    sp_a.zero(c_hs.ex * (_view_p2_hdr(c_pv[1], sp_pv, n_vw, s_a_vars) - Z.Ex.const(FMC.VK_SINKS)), tag="atn.sk_kind")
    sp_a.zero(c_hs.ex * (_view_p2_hdr(c_pv[2], sp_pv, n_vw, s_a_vars) - c_la.ex), tag="atn.sk_l")
    sp_a.zero(c_hs.ex * _view_p2_hdr(c_pv[4], sp_pv, n_vw, s_a_vars), tag="atn.sk_c0")
    ev_b = np.array([o["e_biased"] for o in v_open], dtype=np.int64)
    c_evb = sp_a.col("uni.sk_eb", ev_b, phase=1)
    sp_a.zero(c_evb.ex - _view_p2_hdr(c_pv[5], sp_pv, n_vw, s_a_vars), tag="atn.sk_eb")
    # (c) unpack the vector and extract lane q_hd = t_o * hi + lo
    sp_sv = ctx.space("atn.skv", [("s", s_bits), ("k", k_bits)], padded=False, content=m_at * kt)
    sv_2d = np.stack([o["vals"] for o in v_open]).astype(np.int64)
    c_sv, _, _ = LG.add_signed_i14_col(cir, sp_sv, "uni.skv", sv_2d.reshape(-1))
    p10_fillers.append(LG.bind_packed_i15_to_sponge(
        cir, tag="atn.rlc_sink", n_items=m_at, sp_vec=sp_sv, c_val=c_sv, sp_p2=sp_pv, c_p2_msg=c_pv, r_blk_offset=0,
        n_blk=n_vw, v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=v_w[:, :n_vw, :]))
    hi = np.array([q // t_o for q in qh], dtype=np.int64)
    lo = np.array([q % t_o for q in qh], dtype=np.int64)
    c_hi = sp_a.col("uni.sk_hi", hi, phase=1)
    c_lo = sp_a.col("uni.sk_lo", lo, phase=1)
    sp_a.zero(c_qhd.ex - (Z.Ex.const(t_o) * c_hi.ex + c_lo.ex), tag="atn.sk_qdiv")
    LG.range_check_exact_bits(cir, sp_a, "atn.sk_lo", c_lo, lo, max(1, o_bits))
    n_sl = kt // t_o
    sp_ssl, [c_ssl] = LG.add_onehot_slice_extract(
        ctx, cir, name="atn.sksl", n_items=m_at, n_slices=n_sl, slice_w=t_o, sp_vec=sp_sv, c_vec_cols=[c_sv],
        vec_arrays_3d=[sv_2d.reshape(m_at, n_sl, t_o)], sp_slot=sp_a, c_ridx=c_hi, ridx_1d=np.minimum(hi, n_sl - 1),
        v_alpha_item=v_aa, v_alpha_out=v_arow)
    ohl = np.zeros((m_at, t_o), dtype=np.int64)
    ohl[np.arange(m_at), lo] = 1
    c_ohl = sp_ssl.col("uni.sk_ohl", ohl.reshape(-1), phase=1)
    sp_ssl.zero(c_ohl.ex * (c_ohl.ex - one), tag="atn.sk_ohl_bool")
    o_idx = Z.Ex.atom(Z.IndexP(sp_ssl.vars("o"), 1))
    sel_vals = sv_2d.reshape(m_at, n_sl, t_o)[np.arange(m_at), np.minimum(hi, n_sl - 1)]
    sq = np.sum(ohl * sel_vals, axis=1)
    c_sq = sp_a.col("uni.sk_q", sq, phase=1)
    row_s = sp_ssl.vars("s")
    first_o = Z.Ex.atom(Z.SelLt(sp_ssl.vars("o"), 1))
    a_s = Z.Ex.atom(Z.View(v_aa, varmap=row_s[:v_aa.nbits] + [("const", 0)] * max(0, v_aa.nbits - len(row_s))))
    sv_row = lambda c: Z.Ex.atom(Z.View(c.vec, varmap=row_s[:c.vec.nbits] + [("const", 0)] * max(0, c.vec.nbits - len(row_s))))  # noqa: E731
    cir.sumzero(sp_ssl.nv, sp_ssl.sel() * a_s * (c_ohl.ex - first_o * one), eq_vars=(), tag="atn.sk_ohl_sum")
    cir.sumzero(sp_ssl.nv, sp_ssl.sel() * a_s * (c_ohl.ex * o_idx - first_o * sv_row(c_lo)), eq_vars=(), tag="atn.sk_ohl_pos")
    cir.sumzero(sp_ssl.nv, sp_ssl.sel() * a_s * (c_ohl.ex * c_ssl.ex - first_o * sv_row(c_sq)), eq_vars=(), tag="atn.sk_pick")
    # (d) sink8 = sink * 256 (exact dyadic rescale, gated by has_sink; 0 otherwise)
    q8e = 8 + FMC.SCALE_EXP_BIAS
    sink8 = np.array([MOE._dyadic_rescale(np.array([sq[i]]), int(ev_b[i]), q8e)[0] if hs[i] else 0
                      for i in range(m_at)], dtype=np.int64)
    c_s8 = sp_a.col("uni.sink8", sink8, phase=1)
    sp_a.zero((one - c_hs.ex) * c_s8.ex, tag="atn.sink8_off")
    MOE._dyadic_pair(cir, tag="atn.sink8", sp_item=sp_a, sp_row=sp_a, item_vars_on_row=s_a_vars,
                     e_a=np.full(m_at, q8e), e_b=ev_b, e_a_ex=Z.Ex.const(q8e), e_b_ex=c_evb.ex, c_a=c_s8, a_flat=sink8,
                     c_b=c_sq, b_flat=sq, tol_a=1, tol_b=1, rows_per_item=1, gate_col=c_hs, gate_vals=hs)
    c_r14, r14, c_lt, lt = MOE.add_attention_sink_lse_term(
        ctx, cir, tag="atn.sink", sp_row=sp_a, c_lse8=c_lsek, lse8_vals=lsek_1d, c_sink8=c_s8, sink8_vals=sink8,
        c_has_sink=c_hs, has_sink_vals=hs)
    return c_r14, np.asarray(r14, dtype=np.int64), c_hs, hs, c_lt, np.asarray(lt, dtype=np.int64)


def _bidir_lt_flag(cir, sp, tag: str, idx_ex: Z.Ex, idx_vals, bound_ex: Z.Ex, bound_vals, bits: int = 12):
    """Unique boolean `f == (idx < bound)` via the range-checked bidirectional slack
    `f * (bound - 1 - idx) + (1 - f) * (idx - bound) in [0, 2^bits)`."""
    iv = np.asarray(idx_vals, dtype=np.int64).reshape(-1)
    bv = np.asarray(bound_vals, dtype=np.int64).reshape(-1)
    f = (iv < bv).astype(np.int64)
    sl = np.where(f == 1, bv - 1 - iv, iv - bv).astype(np.int64)
    c_f = sp.col(f"{tag}.f", f, phase=1)
    c_sl = sp.col(f"{tag}.sl", sl, phase=1)
    one = Z.Ex.const(1)
    sp.zero(c_f.ex * (c_f.ex - one), tag=f"{tag}.f_bool")
    sp.zero(c_sl.ex - (c_f.ex * (bound_ex - one - idx_ex) + (one - c_f.ex) * (idx_ex - bound_ex)), tag=f"{tag}.bidir")
    LG.range_check_exact_bits(cir, sp, f"{tag}.sl", c_sl, sl, bits)
    return c_f, f


def _compile_unified_mla(ctx, cir, *, env, wit, lf, sp_a, s_a_vars, sp_av, v_aa, cfg_cols, pub_model_id, p2_B,
                         p10_fillers, pow_fills, v_pw_blk, v_pw_lane, ch_lane, ch_gemm, c_la, c_uq, c_kvhd, c_ltpl,
                         c_koff, c_voff, c_kvsl, c_xq, c_xp, ex_in_ex, w_msgs_fn):
    """Unified GQA / MLA producer front-end (ONE static circuit; `attn_kind` is a private committed cfg bit).

    Always compiles two gated latent pipelines over the envelope-fixed `menv.mla_lat_tiles(.)` row tiles:
      * `kv`: `c_kv = W_kv_a[0 : kv_lora] @ x_p` (every latent row tile Merkle-opened from `Public(model_id)`, per-tile
        GEMM, exact dyadic assembly to ONE canonical exponent), `c_kv_norm = RMSNorm(c_kv, kv_a_layernorm)` against the
        committed RMSNorm-ready gain leaf (`VK_KV_A_LN`, `sub = 1`), active iff `attn_kind == 1`;
      * `q`: the same for `q_a_proj` / `q_a_layernorm` on `x_q`, active iff `q_lora_rank > 0`.
    Inactive pipelines (GQA, or MLA without q-LoRA) carry an all-zero latent (bypass RMSNorm) so every column stays
    pinned.  Returns the muxed producer specs: for `W_q`, `W_k`, `W_v` the tile offset / row-slice columns, the op-code
    expression, the GEMM input column (`x_q | q_a_norm`, `x_p | c_kv_norm`) and its exponent:
      * MLA K slice `u_q < qk_nope / t_o`: `kv_b` row `kv_hd * (nope + v) / t_o + u_q` on `c_kv_norm`;
      * MLA K slice `u_q >= qk_nope / t_o` (`k_pe`, shared by all heads): `kv_a` row `kv_lora / t_o + u_q - nope / t_o`
        on `x_p`;
      * MLA V slice: `kv_b` row `kv_hd * (nope + v) / t_o + nope / t_o + u_q` on `c_kv_norm` (`u_q >= v / t_o` is the
        zero V padding of `v_head_dim < qk head dim`: the V slice must vanish).
    """
    from ..runtime import full_witness as FWm
    A = FWm.prepare_unified_attn_witness(env, wit)
    mc = wit.unified["mc"]
    menv = env.menv
    m_at = env.m_attn
    kt, t_o = menv.k_tile, menv.t_o
    k_bits = (kt - 1).bit_length()
    o_bits = (t_o - 1).bit_length()
    s_bits = sp_a.axes[0][1]
    n_vw = menv.n_vec_data_blocks
    one = Z.Ex.const(1)
    cv = mc.cfg_vals

    def _col(nm, vals):
        return sp_a.col(f"mla.{nm}", np.broadcast_to(np.asarray(vals, dtype=np.int64), (m_at,)).copy(), phase=1)

    def _cfg(nm):
        c = _col(nm, int(cv[nm]))
        blk, lane = FMC.moe_cfg_field_pos(menv, nm)
        LG.bind_scalar_from_space(cir, dst_sp=sp_a, dst_col=c, src_vec=cfg_cols[lane].vec, src_offset=blk,
                                  tag=f"atn.cfg_{nm}")
        return c

    def _on_av(c):
        return Z.Ex.atom(Z.View(c.vec, varmap=sp_av.vars("s")))

    # (a) private MLA geometry (committed cfg) + per-draw flags
    c_ak, c_kvl, c_ql = _cfg("attn_kind"), _cfg("kv_lora_rank"), _cfg("q_lora_rank")
    c_nope, c_vhd = _cfg("qk_nope_head_dim"), _cfg("v_head_dim")
    is_mla = int(A["is_mla"])
    m_arr = np.full(m_at, is_mla, dtype=np.int64)
    sp_a.zero(c_ak.ex * (c_ak.ex - one), tag="atn.mla_bool")
    c_nsl, c_vsl = _col("nope_sl", A["nope_sl"]), _col("v_sl", A["v_sl"])
    c_klat, c_qlat = _col("kv_lat_sl", A["lat_sl"]["kv"]), _col("q_lat_sl", A["lat_sl"]["q"])
    c_kvbst = _col("kvb_st", A["kvb_st"])
    for c_d, c_n, tg in ((c_nsl, c_nope, "nsl"), (c_vsl, c_vhd, "vsl"), (c_klat, c_kvl, "klat"), (c_qlat, c_ql, "qlat")):
        sp_a.zero(Z.Ex.const(t_o) * c_d.ex - c_n.ex, tag=f"atn.mla_{tg}_div")
    sp_a.zero(c_kvbst.ex - (c_nsl.ex + c_vsl.ex), tag="atn.mla_kvbst")
    ql_arr = np.full(m_at, int(cv["q_lora_rank"]), dtype=np.int64)
    c_hq, hq_arr = _add_is_nonzero(sp_a, "atn.mla_hasql", c_ql.ex, ql_arr)
    sp_a.zero(c_hq.ex * (one - c_ak.ex), tag="atn.mla_hasql_mla")
    uq = np.asarray(wit.attn_u_q, dtype=np.int64)
    c_isn, isn = _bidir_lt_flag(cir, sp_a, "atn.mla_isnope", c_uq.ex, uq, c_nsl.ex, np.full(m_at, A["nope_sl"]))
    c_vin_f, vin_f = _bidir_lt_flag(cir, sp_a, "atn.mla_vin", c_uq.ex, uq, c_vsl.ex, np.full(m_at, A["v_sl"]))
    islk = m_arr * isn
    ivp = m_arr * (1 - vin_f)
    c_islk, c_ivp = _col("islk", islk), _col("ivp", ivp)
    sp_a.zero(c_islk.ex - c_ak.ex * c_isn.ex, tag="atn.mla_islk")
    sp_a.zero(c_ivp.ex - c_ak.ex * (one - c_vin_f.ex), tag="atn.mla_ivp")
    lm_vals = {nm: np.array([int(mc.layer_meta[int(l)][nm]) for l in wit.attn_l], dtype=np.int64)
               for nm in ("kv_a_off", "kv_b_off", "q_a_off")}
    c_lo = {}
    for nm, v in lm_vals.items():
        c_lo[nm] = _col(nm, v)
        sp_a.zero(c_lo[nm].ex - lf(nm), tag=f"atn.mla_{nm}")
    exin_arr = np.array([int(o["e_x_biased"]) for o in wit.attn_norm_open], dtype=np.int64)
    c_exin = _col("ex_in", exin_arr)
    sp_a.zero(c_exin.ex - ex_in_ex, tag="atn.mla_exin")

    # (b) latent pipelines
    def _latent(w, c_x, gate_c, gate_v, c_latsl, c_latdim, off_nm, op_code, vk):
        L = A["lat"][w]
        nl = A["n_lat"][w]
        lb = (nl - 1).bit_length()
        n_it = m_at * nl
        s_mla = max(1, (m_at - 1).bit_length())
        while ((1 << s_mla) - m_at) * nl < 32 or (s_mla + lb) < 6:
            s_mla += 1
        sb_i = s_mla + lb
        s_pad = [("const", 0)] * max(0, s_bits - s_mla)
        sp_li = ctx.space(f"atn.{w}lat.it", [("s", sb_i)], padded=False, content=n_it)
        li_vars = sp_li.vars("s")
        i_ex = Z.Ex.atom(Z.IndexP(li_vars[:lb], 1)) if lb else Z.Ex.const(0)
        i_vals = np.tile(np.arange(nl, dtype=np.int64), m_at)

        def _sl(c):
            return Z.Ex.atom(Z.View(c.vec, varmap=li_vars[lb:lb + s_mla] + s_pad))

        c_lt, lt = _bidir_lt_flag(cir, sp_li, f"atn.{w}lat.lt", i_ex, i_vals, _sl(c_latsl),
                                  np.full(n_it, A["lat_sl"][w], dtype=np.int64))
        act = L["act"].reshape(-1)
        c_act = sp_li.col(f"{w}lat.act", act, phase=1)
        sp_li.zero(c_act.ex - _sl(gate_c) * c_lt.ex, tag=f"atn.{w}lat.act_eq")
        opens = [o for row in L["opens"] for o in row]
        wm = w_msgs_fn(opens)
        sp_w, _, cw_m, _, cw_i, w_ml = P2M.add_sponge_merkle_openings_region(
            ctx, f"atn.p2{w}lat", n_items=n_it, n_sponge_blocks=menv.n_w_blocks, tree_depth=menv.weight_tree_depth,
            root_pub_atoms=pub_model_id, msg_words_3d=wm, siblings_3d=np.stack([o["siblings"] for o in opens]),
            dir_bits_2d=np.stack([o["dir_bits"] for o in opens]), domain_sponge=FMC.DOM_W_TILE, min_s_bits=sb_i,
            B=p2_B)
        w_hdr_r = menv.n_w_data_blocks
        sp_wbits = sp_w.axes[0][1]
        if sp_wbits != sb_i:
            raise ValueError("latent tile region / item space bit mismatch")
        hdr = [_view_p2_hdr(cw_m[j], sp_w, w_hdr_r, li_vars) for j in range(8)]
        exp_idx = _sl(c_ltpl) + _sl(c_lo[off_nm]) + i_ex
        sp_li.zero(_view_p2_hdr(cw_i, sp_w, w_ml, li_vars) - hdr[0], tag=f"atn.{w}lat.iacc")
        sp_li.zero(c_act.ex * (hdr[0] - exp_idx), tag=f"atn.{w}lat.h0")
        sp_li.zero(c_act.ex * (hdr[1] - Z.Ex.const(op_code)), tag=f"atn.{w}lat.op")
        sp_li.zero(c_act.ex * (hdr[2] - _sl(c_la)), tag=f"atn.{w}lat.l")
        sp_li.zero(c_act.ex * (hdr[3] - i_ex), tag=f"atn.{w}lat.rs")
        sp_li.zero(c_act.ex * hdr[4], tag=f"atn.{w}lat.kc0")
        # per-tile GEMM `cen_i = floor(W_i @ x / 1024)` on the replicated input
        sp_xr = ctx.space(f"atn.{w}lat.x", [("s", sb_i), ("k", k_bits)], padded=False, content=n_it * kt)
        x_2d = np.asarray(wit.attn_x_p if w == "kv" else wit.attn_x_q, dtype=np.int64)
        xr_2d = np.repeat(x_2d, nl, axis=0)
        c_xr, _, c_xr_abs = LG.add_signed_i14_col(cir, sp_xr, f"{w}lat.xr", xr_2d.reshape(-1))
        sp_xr.zero(c_xr.ex - Z.Ex.atom(Z.View(c_x.vec, varmap=sp_xr.vars("k") + sp_xr.vars("s")[lb:lb + s_mla] + s_pad)),
                   tag=f"atn.{w}lat.xr_eq")
        s_mac_bits = LG.safe_grid_s_bits(n_it, t_o * kt, min_s_bits=sb_i)
        v_arl = LG.add_pow_vec(cir, f"atn.{w}lat.alpha_row", o_bits + s_mac_bits, n_it * t_o, ch_gemm)
        nb_it = max(s_mac_bits, sb_i)
        v_ali = LG.add_pow_vec(cir, f"atn.{w}lat.alpha_it", nb_it, n_it, ch_gemm)
        pow_fills.extend([(v_arl, n_it * t_o), (v_ali, n_it)])
        tiles = np.stack([o["w_tile"] for o in opens]).astype(np.int64)
        sp_mac, sp_row, c_w, _, c_cen, _, cen_q, _ = LG.add_gemm_tiles_check(
            ctx, cir, name=f"atn.{w}lat", n_items=n_it, t_o=t_o, k_tile=kt, w_tiles_3d=tiles, sp_x=sp_xr, c_x=c_xr,
            c_xabs=c_xr_abs, x_2d=xr_2d, y_obs_2d=None, v_alpha_row=v_arl)
        p10_fillers.append(LG.bind_packed_i15_to_sponge(
            cir, tag=f"atn.rlc_{w}lat", n_items=n_it, sp_vec=_FlatMacSpace(sp_mac), c_val=c_w, sp_p2=sp_w,
            c_p2_msg=cw_m, r_blk_offset=0, n_blk=menv.n_w_data_blocks, v_alpha_item=v_ali, v_pw_blk=v_pw_blk,
            v_pw_lane=v_pw_lane, ch_lane=ch_lane, p2_msgs_slice_3d=wm[:, :menv.n_w_data_blocks, :]))
        # exact dyadic assembly of the latent `h[s, i * t_o + o]` (one canonical exponent per draw)
        row_s = sp_row.vars("s")
        row_o = sp_row.vars("o")
        h2d = L["h"]
        c_h, _, c_h_abs = LG.add_signed_i14_col(cir, sp_av, f"{w}lat.h", h2d.reshape(-1), max_abs_bits=13)
        h_rows = h2d[:, :nl * t_o].reshape(n_it, t_o)
        c_hrow = sp_row.col(f"{w}lat.hrow", h_rows.reshape(-1), phase=1)
        h_vmap = row_o + row_s[:lb] + [("const", 0)] * (k_bits - o_bits - lb) + row_s[lb:lb + s_mla] + s_pad
        sp_row.zero(c_hrow.ex - Z.Ex.atom(Z.View(c_h.vec, varmap=h_vmap)), tag=f"atn.{w}lat.hrow_eq")
        act_row = Z.Ex.atom(Z.View(c_act.vec, varmap=row_s[:sb_i]))
        beff = act[:, None] * cen_q.reshape(n_it, t_o)
        c_beff = sp_row.col(f"{w}lat.beff", beff.reshape(-1), phase=1)
        sp_row.zero(c_beff.ex - act_row * c_cen.ex, tag=f"atn.{w}lat.beff_eq")
        c_elat = _col(f"{w}lat_e", L["e_b"])
        ew_it = np.array([int(o["ew_biased"]) for o in opens], dtype=np.int64)
        exin_it = np.repeat(exin_arr, nl)
        elat_it = np.repeat(L["e_b"], nl)
        ecen = np.where(act == 1, ew_it + exin_it - FMC.SCALE_EXP_BIAS - 10, elat_it).astype(np.int64)
        c_ecen = sp_li.col(f"{w}lat.ecen", ecen, phase=1)
        sp_li.zero(c_ecen.ex - (c_act.ex * (hdr[5] + _sl(c_exin) - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10))
                                + (one - c_act.ex) * _sl(c_elat)), tag=f"atn.{w}lat.ecen_eq")
        LG.add_dyadic_pair_eq(
            cir, tag=f"atn.{w}lat.asm", sp_slot=sp_li, sp_row=sp_row, e_a_1d=elat_it, e_b_1d=ecen,
            e_a_ex=_sl(c_elat), e_b_ex=c_ecen.ex, c_a=c_hrow, a_2d=h_rows, c_b=c_beff, b_2d=beff, tol_a=2, tol_b=2)
        # zero padding beyond the latent rank + canonical exponent (gated: inactive latents are all-zero)
        k_ex = Z.Ex.atom(Z.IndexP(sp_av.vars("k"), 1))
        k_grid = np.broadcast_to(np.arange(kt, dtype=np.int64)[None, :], (m_at, kt))
        dim_v = np.full(m_at, A["lat_sl"][w] * t_o, dtype=np.int64)
        # RMSNorm-ready latent gain leaf (`sub = 1`) of THIS layer; inactive draws open the final-norm leaf (unused)
        v_open = L["vopen"]
        v_w = np.stack([o["words"].reshape(n_vw + 2, 8) for o in v_open])
        sp_pv, _, c_pv, _, c_pv_i, pv_ml = P2M.add_sponge_merkle_openings_region(
            ctx, f"atn.p2{w}ln", n_items=m_at, n_sponge_blocks=n_vw + 2, tree_depth=menv.weight_tree_depth,
            root_pub_atoms=pub_model_id, msg_words_3d=v_w, siblings_3d=np.stack([o["siblings"] for o in v_open]),
            dir_bits_2d=np.stack([o["dir_bits"] for o in v_open]), domain_sponge=FMC.DOM_VEC, min_s_bits=s_bits,
            B=p2_B)
        vh = [_view_p2_hdr(c_pv[j], sp_pv, n_vw, s_a_vars) for j in range(8)]
        sp_a.zero(_view_p2_hdr(c_pv_i, sp_pv, pv_ml, s_a_vars) - vh[0], tag=f"atn.{w}ln.iacc")
        sp_a.zero(gate_c.ex * (vh[1] - Z.Ex.const(vk)), tag=f"atn.{w}ln.kind")
        sp_a.zero(gate_c.ex * (vh[2] - c_la.ex), tag=f"atn.{w}ln.l")
        sp_a.zero(gate_c.ex * (vh[3] - one), tag=f"atn.{w}ln.sub1")
        sp_a.zero(gate_c.ex * vh[4], tag=f"atn.{w}ln.c0")
        sp_a.zero(gate_c.ex * (vh[6] - Z.Ex.const(FMC.FORMAT_RMS_GAMMA)), tag=f"atn.{w}ln.fmt")
        gam_2d = np.stack([o["vals"] for o in v_open]).astype(np.int64)
        c_gam, _, _ = LG.add_signed_i14_col(cir, sp_av, f"{w}ln.gam", gam_2d.reshape(-1))
        p10_fillers.append(LG.bind_packed_i15_to_sponge(
            cir, tag=f"atn.rlc_{w}ln", n_items=m_at, sp_vec=sp_av, c_val=c_gam, sp_p2=sp_pv, c_p2_msg=c_pv,
            r_blk_offset=0, n_blk=n_vw, v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
            p2_msgs_slice_3d=v_w[:, :n_vw, :]))
        c_exn = _col(f"{w}ln_ex", L["e_xn_b"])
        sp_a.zero(gate_c.ex * (c_exn.ex - vh[5]) + (one - gate_c.ex) * (c_exn.ex - c_exin.ex), tag=f"atn.{w}ln.ex")
        c_xn, _, c_xn_abs = LG.add_signed_i14_col(cir, sp_av, f"{w}lat.xn", L["xn"].reshape(-1))
        LG.add_prefix_zero_pad_check(
            cir, sp_av, tag=f"atn.{w}lat.pad", coord_ex=k_ex, coord_vals_1d=k_grid.reshape(-1),
            bound_ex_on_vec=_on_av(c_latdim), bound_vals_1d=np.repeat(dim_v, kt), max_bits=max(13, k_bits + 1),
            zero_cols=[("h", c_h), ("xn", c_xn)])
        bnd = dim_v + (1 - np.asarray(gate_v, dtype=np.int64)) * int(kt)
        c_bnd = _col(f"{w}lat_bnd", bnd)
        sp_a.zero(c_bnd.ex - (c_latdim.ex + (one - gate_c.ex) * Z.Ex.const(kt)), tag=f"atn.{w}lat.bnd")
        LG.add_canonical_dyadic_scale_check(
            cir, tag=f"atn.{w}lat.can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_av, slot_vmap_on_vec=sp_av.vars("s"),
            ind0_on_vec=sp_av.ind(k=0), abs_ex_on_vec=c_h_abs.ex, abs_2d=np.abs(h2d), e_b_1d=L["e_b"],
            e_b_ex=c_elat.ex, e_min_b=40, e_max_b=88, min_canonical_mag=4096, v_alpha_item=v_aa,
            coord_bounds=[("k", k_ex, k_grid, c_bnd.ex, bnd, max(13, k_bits + 1))], c_gate=gate_c, gate_1d=gate_v)
        LG.add_positive_rmsnorm_check(
            cir, tag=f"atn.{w}lat.rms", n_items=m_at, sp_slot=sp_a, sp_vec=sp_av, c_hraw=c_h, hraw_2d=h2d,
            c_gamma=c_gam, gamma_2d=gam_2d, c_xout=c_xn, xout_2d=L["xn"], v_alpha_item=v_aa, c_is_active=gate_c,
            is_active_1d=gate_v)
        return c_xn, c_exn

    c_ckvn, c_ekvn = _latent("kv", c_xp, c_ak, m_arr, c_klat, c_kvl, "kv_a_off", FMC.OP_KV_A, FMC.VK_KV_A_LN)
    c_qan, c_eqan = _latent("q", c_xq, c_hq, hq_arr, c_qlat, c_ql, "q_a_off", FMC.OP_Q_A, FMC.VK_Q_A_LN)

    # (c) muxed producer GEMM inputs + exponents
    def _mux_x(tag, c_base, c_alt, c_sel, x_2d):
        c_m, _, c_m_abs = LG.add_signed_i14_col(cir, sp_av, f"mla.{tag}", np.asarray(x_2d, dtype=np.int64).reshape(-1))
        sp_av.zero(c_m.ex - (c_base.ex + _on_av(c_sel) * (c_alt.ex - c_base.ex)), tag=f"atn.mla_{tag}")
        return c_m, c_m_abs

    def _mux_e(tag, c_alt, c_sel, vals):
        c_e = _col(tag, vals)
        sp_a.zero(c_e.ex - (c_exin.ex + c_sel.ex * (c_alt.ex - c_exin.ex)), tag=f"atn.mla_{tag}")
        return c_e

    c_xqin, c_xqin_abs = _mux_x("xqin", c_xq, c_qan, c_hq, A["x_qin"])
    c_xkin, c_xkin_abs = _mux_x("xkin", c_xp, c_ckvn, c_islk, A["x_kin"])
    c_xvin, c_xvin_abs = _mux_x("xvin", c_xp, c_ckvn, c_ak, A["x_vin"])
    c_exq = _mux_e("exqin", c_eqan, c_hq, A["ex_qin"])
    c_exk = _mux_e("exkin", c_ekvn, c_islk, A["ex_kin"])
    c_exv = _mux_e("exvin", c_ekvn, c_ak, A["ex_vin"])

    # (d) muxed tile coordinates / op codes
    kvh = np.asarray(wit.attn_kv_hd, dtype=np.int64)
    kvsl = kvh * (mc.geom.head_dim // t_o) + uq
    kvhst = kvh * A["kvb_st"]
    c_kvhst = _col("kvhst", kvhst)
    sp_a.zero(c_kvhst.ex - c_kvhd.ex * c_kvbst.ex, tag="atn.mla_kvhst")
    rs_k = np.where(m_arr == 0, kvsl, np.where(isn == 1, kvhst + uq, A["lat_sl"]["kv"] + uq - A["nope_sl"]))
    c_rsk = _col("rs_k", rs_k)
    sp_a.zero(c_rsk.ex - ((one - c_ak.ex) * c_kvsl.ex + c_islk.ex * (c_kvhst.ex + c_uq.ex)
                          + (c_ak.ex - c_islk.ex) * (c_klat.ex + c_uq.ex - c_nsl.ex)), tag="atn.mla_rsk")
    koff = np.full(m_at, mc.geom.k_off, dtype=np.int64)
    voff = np.full(m_at, mc.geom.v_off, dtype=np.int64)
    off_k = np.where(m_arr == 0, koff, np.where(isn == 1, lm_vals["kv_b_off"], lm_vals["kv_a_off"]))
    c_offk = _col("off_k", off_k)
    sp_a.zero(c_offk.ex - ((one - c_ak.ex) * c_koff.ex + c_islk.ex * c_lo["kv_b_off"].ex
                           + (c_ak.ex - c_islk.ex) * c_lo["kv_a_off"].ex), tag="atn.mla_offk")
    uv = uq * (1 - ivp)
    c_uv = _col("uv", uv)
    sp_a.zero(c_uv.ex - c_uq.ex * (one - c_ivp.ex), tag="atn.mla_uv")
    rs_v = np.where(m_arr == 0, kvsl, kvhst + A["nope_sl"] + uv)
    c_rsv = _col("rs_v", rs_v)
    sp_a.zero(c_rsv.ex - ((one - c_ak.ex) * c_kvsl.ex + c_ak.ex * (c_kvhst.ex + c_nsl.ex + c_uv.ex)), tag="atn.mla_rsv")
    off_v = np.where(m_arr == 0, voff, lm_vals["kv_b_off"])
    c_offv = _col("off_v", off_v)
    sp_a.zero(c_offv.ex - ((one - c_ak.ex) * c_voff.ex + c_ak.ex * c_lo["kv_b_off"].ex), tag="atn.mla_offv")
    op_q = Z.Ex.const(FMC.OP_Q) + c_hq.ex * Z.Ex.const(FMC.OP_Q_B - FMC.OP_Q)
    op_k = ((one - c_ak.ex) * Z.Ex.const(FMC.OP_K) + c_islk.ex * Z.Ex.const(FMC.OP_KV_B)
            + (c_ak.ex - c_islk.ex) * Z.Ex.const(FMC.OP_KV_A))
    op_v = (one - c_ak.ex) * Z.Ex.const(FMC.OP_V) + c_ak.ex * Z.Ex.const(FMC.OP_KV_B)
    return {
        "q": {"op": op_q, "x": (c_xqin, c_xqin_abs, A["x_qin"]), "e": (c_exq, A["ex_qin"])},
        "k": {"op": op_k, "off": c_offk, "rs": c_rsk, "x": (c_xkin, c_xkin_abs, A["x_kin"]), "e": (c_exk, A["ex_kin"])},
        "v": {"op": op_v, "off": c_offv, "rs": c_rsv, "x": (c_xvin, c_xvin_abs, A["x_vin"]), "e": (c_exv, A["ex_vin"])},
        "ivp": (c_ivp, ivp),
    }


def compile_attn_sublayer(
    ctx: G.Ctx,
    cir: Z.Circuit,
    *,
    env: FTC.FullInferenceEnvelope,
    stmt: FTC.FullInferenceStatement,
    wit: FW.FullInferenceWitness,
    pub_model_id: list[R2.PublicAtom],
    pub_trace_root: list[R2.PublicAtom],
    pub_spot_seed: list[R2.PublicAtom],
    cfg_cols: dict,
    tok_bounds: dict,
    v_pw_blk,
    v_pw_lane,
    ch_gemm: R2.ChallengeAtom,
    ch_lane: R2.ChallengeAtom,
    p2_B,
):
    m_at = env.m_attn
    menv = env.menv
    kt = menv.k_tile
    t_o = menv.t_o
    hd_max = menv.head_dim_max
    t_pad = env.t_pad
    n_pages = env.n_kv_pages_max
    k_bits = (kt - 1).bit_length()
    o_bits = (t_o - 1).bit_length()
    hd_bits = (hd_max - 1).bit_length()
    tau_bits = (t_pad - 1).bit_length()
    p_bits = (n_pages - 1).bit_length() if n_pages > 1 else 0
    quarter = 1 << (env.trace_tree_depth - 2)

    s_bits = LG.safe_bits(m_at, min_bits=6)
    s_kv_s = max(1, (m_at - 1).bit_length())
    while ((1 << s_kv_s) - m_at) * n_pages < 32 or (s_kv_s + p_bits) < 6:
        s_kv_s += 1
    s_kv_pad = [("const", 0)] * max(0, s_bits - s_kv_s)
    sp_a = ctx.space("atn.slot", [("s", s_bits)], padded=False, content=m_at)
    s_a_vars = sp_a.vars("s")
    v_aa = LG.add_pow_vec(cir, "atn.alpha_s", s_bits, m_at, ch_gemm)
    v_arow = LG.add_pow_vec(cir, "atn.alpha_row", s_bits + o_bits, m_at * t_o, ch_gemm)
    v_ahd = LG.add_pow_vec(cir, "atn.alpha_hd", s_bits + hd_bits, m_at * hd_max, ch_gemm)
    v_atau = LG.add_pow_vec(cir, "atn.alpha_tau", s_kv_s + tau_bits, m_at * t_pad, ch_gemm)

    g = wit.geom
    c_nl = sp_a.col("nl", np.full(m_at, g.n_layers, dtype=np.int64), phase=1)
    c_dm = sp_a.col("dm", np.full(m_at, g.d_model, dtype=np.int64), phase=1)
    c_hd = sp_a.col("hd", np.full(m_at, g.head_dim, dtype=np.int64), phase=1)
    c_nq = sp_a.col("nq", np.full(m_at, g.n_q_heads, dtype=np.int64), phase=1)
    c_nkv = sp_a.col("nkv", np.full(m_at, g.n_kv_heads, dtype=np.int64), phase=1)
    c_gqar = sp_a.col("gqar", np.full(m_at, g.gqa_ratio, dtype=np.int64), phase=1)
    c_tpl = sp_a.col("tpl", np.full(m_at, g.tiles_per_layer, dtype=np.int64), phase=1)
    c_qoff = sp_a.col("qoff", np.full(m_at, g.q_off, dtype=np.int64), phase=1)
    c_koff = sp_a.col("koff", np.full(m_at, g.k_off, dtype=np.int64), phase=1)
    c_voff = sp_a.col("voff", np.full(m_at, g.v_off, dtype=np.int64), phase=1)
    c_ooff = sp_a.col("ooff", np.full(m_at, g.o_off, dtype=np.int64), phase=1)
    c_nbase = sp_a.col("nbase", np.full(m_at, g.norm_base, dtype=np.int64), phase=1)
    c_rbase = sp_a.col("rbase", np.full(m_at, g.rope_base, dtype=np.int64), phase=1)
    c_hqkn = sp_a.col("hqkn", np.full(m_at, g.has_qk_norm, dtype=np.uint8), phase=1)
    c_isqrt = sp_a.col("isqrt", np.full(m_at, g.inv_sqrt_dh_q14, dtype=np.int64), phase=1)
    for dst_c, (blk_i, lane_j), tg in (
        (c_nl, (0, 0), "atn.cfg_nl"), (c_dm, (0, 1), "atn.cfg_dm"),
        (c_hd, (0, 4), "atn.cfg_hd"), (c_nq, (0, 5), "atn.cfg_nq"),
        (c_nkv, (0, 6), "atn.cfg_nkv"), (c_gqar, (0, 7), "atn.cfg_gqar"),
        (c_tpl, (1, 1), "atn.cfg_tpl"), (c_qoff, (1, 2), "atn.cfg_qoff"),
        (c_koff, (1, 3), "atn.cfg_koff"), (c_voff, (1, 4), "atn.cfg_voff"),
        (c_ooff, (1, 5), "atn.cfg_ooff"), (c_nbase, (2, 2), "atn.cfg_nbase"),
        (c_rbase, (2, 3), "atn.cfg_rbase"), (c_hqkn, (2, 7), "atn.cfg_hqkn"),
        (c_isqrt, (3, 7), "atn.cfg_isqrt"),
    ):
        LG.bind_scalar_from_space(cir, dst_sp=sp_a, dst_col=dst_c, src_vec=cfg_cols[lane_j].vec, src_offset=blk_i, tag=tg)

    c_pref_cnt = sp_a.col("pref_cnt", np.full(m_at, tok_bounds["prefill_cnt"], dtype=np.int64), phase=1)
    c_dec_st = sp_a.col("dec_st", np.full(m_at, tok_bounds["decode_start"], dtype=np.int64), phase=1)
    c_dec_cnt = sp_a.col("dec_cnt", np.full(m_at, tok_bounds["decode_cnt"], dtype=np.int64), phase=1)
    c_nexec = sp_a.col("nexec", np.full(m_at, tok_bounds["n_exec"], dtype=np.int64), phase=1)
    for dst_c, src_c, tg in (
        (c_pref_cnt, tok_bounds["c_pref_cnt"], "atn.pref_cnt"),
        (c_dec_st, tok_bounds["c_dec_st"], "atn.dec_st"),
        (c_dec_cnt, tok_bounds["c_dec_cnt"], "atn.dec_cnt"),
        (c_nexec, tok_bounds["c_nexec"], "atn.nexec"),
    ):
        LG.bind_scalar_from_space(cir, dst_sp=sp_a, dst_col=dst_c, src_vec=src_c.vec, src_offset=0, tag=tg)

    # 1. Seed-derived coordinates (`8 * m_attn` draws: j=0..5 active, j=6..7 mod_n=1)
    ss4 = np.array(stmt.spot_seed_fp4(), dtype=np.uint64)
    sp_drw, c_d_slo, c_d_modn = LG.add_seed_mod_draws(
        ctx, name="atn.drw", n_draws=8 * m_at,
        spot_seed_pub_atoms=pub_spot_seed, spot_seed_vals=ss4,
        mod_n_1d=wit.attn_draw_modn, domain_draw=FTC.DRAW_DOM_ATTN,
        min_s_bits=s_bits + 3, B=p2_B,
    )
    dr_r_fix = [("const", 0), ("const", 0)]
    s_a_for_dr = s_a_vars[:sp_drw.axes[0][1] - 3]

    def _drw_col(col, j_off: int) -> Z.Ex:
        j_fix = [("const", j_off & 1), ("const", (j_off >> 1) & 1), ("const", (j_off >> 2) & 1)]
        return Z.Ex.atom(Z.View(col.vec, varmap=dr_r_fix + j_fix + s_a_for_dr))

    is_dec_s = np.array([0 if s < (m_at // 2) else 1 for s in range(m_at)], dtype=np.uint8)
    c_is_dec = sp_a.col("is_dec", is_dec_s, phase=1)
    sp_a.zero(c_is_dec.ex - (Z.Ex.const(1) - sp_a.lt("s", m_at // 2)), tag="atn.is_dec_eq")

    c_ta = sp_a.col("t", wit.attn_t, phase=1)
    c_la = sp_a.col("l", wit.attn_l, phase=1)
    c_qhd = sp_a.col("qhd", wit.attn_q_hd, phase=1)
    c_kvhd = sp_a.col("kvhd", wit.attn_kv_hd, phase=1)
    c_taup = sp_a.col("taup", wit.attn_tau_p, phase=1)
    c_uq = sp_a.col("uq", wit.attn_u_q, phase=1)
    c_ro = sp_a.col("ro", wit.attn_r_o, phase=1)
    n_hd_sl_val = g.head_dim // t_o
    c_nhdsl = sp_a.col("nhdsl", np.full(m_at, n_hd_sl_val, dtype=np.int64), phase=1)
    sp_a.zero(Z.Ex.const(t_o) * c_nhdsl.ex - c_hd.ex, tag="atn.nhdsl_eq")

    sp_a.zero(_drw_col(c_d_modn, 0) - ((Z.Ex.const(1) - c_is_dec.ex) * c_pref_cnt.ex + c_is_dec.ex * c_dec_cnt.ex), tag="atn.mn_t")
    sp_a.zero(_drw_col(c_d_modn, 1) - c_nl.ex, tag="atn.mn_l")
    sp_a.zero(_drw_col(c_d_modn, 2) - c_nq.ex, tag="atn.mn_qhd")
    sp_a.zero(_drw_col(c_d_modn, 3) - (c_ta.ex + Z.Ex.const(1)), tag="atn.mn_taup")
    sp_a.zero(_drw_col(c_d_modn, 4) - c_nhdsl.ex, tag="atn.mn_uq")
    sp_a.zero(Z.Ex.const(t_o) * _drw_col(c_d_modn, 5) - c_dm.ex, tag="atn.mn_ro")
    sp_a.zero(_drw_col(c_d_modn, 6) - Z.Ex.const(1), tag="atn.mn_d6")
    sp_a.zero(_drw_col(c_d_modn, 7) - Z.Ex.const(1), tag="atn.mn_d7")

    sp_a.zero(c_ta.ex - (c_is_dec.ex * c_dec_st.ex + _drw_col(c_d_slo, 0)), tag="atn.t_eq")
    sp_a.zero(c_la.ex - _drw_col(c_d_slo, 1), tag="atn.l_eq")
    sp_a.zero(c_qhd.ex - _drw_col(c_d_slo, 2), tag="atn.qhd_eq")
    sp_a.zero(c_taup.ex - _drw_col(c_d_slo, 3), tag="atn.taup_eq")
    sp_a.zero(c_uq.ex - _drw_col(c_d_slo, 4), tag="atn.uq_eq")
    sp_a.zero(c_ro.ex - _drw_col(c_d_slo, 5), tag="atn.ro_eq")

    # GQA head division: `q_hd == kv_hd * gqa_ratio + gqa_rem`, `0 <= gqa_rem < gqa_ratio`!
    gqa_rem = wit.attn_q_hd - wit.attn_kv_hd * g.gqa_ratio
    gqa_rsl = (g.gqa_ratio - 1) - gqa_rem
    c_grem = sp_a.col("gqa_rem", gqa_rem, phase=1)
    c_grsl = sp_a.col("gqa_rsl", gqa_rsl, phase=1)
    sp_a.zero(c_qhd.ex - (c_kvhd.ex * c_gqar.ex + c_grem.ex), tag="atn.gqa_div")
    sp_a.zero(c_grsl.ex - (c_gqar.ex - Z.Ex.const(1) - c_grem.ex), tag="atn.gqa_rem_lt")
    LG.range_check(cir, sp_a, "atn.kvhd", c_kvhd, wit.attn_kv_hd, LG.N_LIMBS_U14)
    LG.range_check(cir, sp_a, "atn.grem", c_grem, gqa_rem, LG.N_LIMBS_U14)
    LG.range_check(cir, sp_a, "atn.grsl", c_grsl, gqa_rsl, LG.N_LIMBS_U14)

    # 2. Open `State(t_a, l_a)`, `State(tau_p, l_a)`, `norm_leaf[2*l_a]`, `rope_leaf[t_a]`, `rope_leaf[tau_p]`!
    n_vw = menv.n_vec_data_blocks
    def _st_msgs(opens):
        return np.stack([
            FTC.encode_state_leaf_words_batch(
                env, np.array([o["leaf_idx"]]), np.array([o["t"]]), np.array([o["l"]]),
                o["h_in"][None, :].astype(np.int16), o["h_mid"][None, :].astype(np.int16), o["o_attn"][None, :].astype(np.int16),
                np.array([o["ehin_b"]]), np.array([o["ehmid_b"]]), np.array([o["eo_b"]]),
                tok_bounds["n_exec"], g.n_layers, o["salt"][None, :],
            )[0].reshape(env.n_state_blocks, 8)
            for o in opens
        ], axis=0)

    stq_msgs = _st_msgs(wit.attn_st_q_open)
    stp_msgs = _st_msgs(wit.attn_st_p_open)
    sp_stq, _, c_stq_msg, _, c_stq_iacc, stq_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2stq", n_items=m_at, n_sponge_blocks=env.n_state_blocks, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_trace_root, msg_words_3d=stq_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.attn_st_q_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.attn_st_q_open]),
        domain_sponge=FTC.DOM_TR_STATE, fixed_top_bits=(0, 0), min_s_bits=s_bits, B=p2_B,
    )
    sp_stp, _, c_stp_msg, _, c_stp_iacc, stp_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2stp", n_items=m_at, n_sponge_blocks=env.n_state_blocks, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_trace_root, msg_words_3d=stp_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.attn_st_p_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.attn_st_p_open]),
        domain_sponge=FTC.DOM_TR_STATE, fixed_top_bits=(0, 0), min_s_bits=s_bits, B=p2_B,
    )

    win_1d = np.array([int(o.get("attn_win", 0)) for o in wit.attn_norm_open], dtype=np.int64)
    nrm_msgs = np.stack([
        FMC.apply_norm_win_word(menv, FMC.encode_norm_leaf_words(
            menv, o["leaf_idx"], int(wit.attn_l[s]), 0,
            o["gamma_main"].astype(np.int16), o["e_x_biased"],
            o["q_gamma"].astype(np.int16), o["k_gamma"].astype(np.int16),
            g.has_qk_norm, o["e_q_biased"], o["e_k_biased"], o["salt"],
        ), int(win_1d[s])).reshape(menv.n_norm_blocks, 8)
        for s, o in enumerate(wit.attn_norm_open)
    ], axis=0)
    sp_nrm, _, c_nrm_msg, _, c_nrm_iacc, nrm_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2nrm", n_items=m_at, n_sponge_blocks=menv.n_norm_blocks, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=nrm_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.attn_norm_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.attn_norm_open]),
        domain_sponge=FMC.DOM_NORM, min_s_bits=s_bits, B=p2_B,
    )

    def _rp_msgs(opens):
        return FMC.encode_rope_leaf_words_batch(
            menv,
            np.array([o["leaf_idx"] for o in opens], dtype=np.int64),
            np.array([o["pos"] for o in opens], dtype=np.int64),
            np.stack([o["cos_q13"].astype(np.int16) for o in opens]),
            np.stack([o["sin_q13"].astype(np.int16) for o in opens]),
            np.stack([o["salt"] for o in opens]),
        ).reshape(len(opens), menv.n_rope_blocks, 8)

    rpq_msgs = _rp_msgs(wit.attn_rope_q_open)
    rpp_msgs = _rp_msgs(wit.attn_rope_p_open)
    sp_rpq, _, c_rpq_msg, _, c_rpq_iacc, rpq_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2rpq", n_items=m_at, n_sponge_blocks=menv.n_rope_blocks, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=rpq_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.attn_rope_q_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.attn_rope_q_open]),
        domain_sponge=FMC.DOM_ROPE, min_s_bits=s_bits, B=p2_B,
    )
    sp_rpp, _, c_rpp_msg, _, c_rpp_iacc, rpp_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2rpp", n_items=m_at, n_sponge_blocks=menv.n_rope_blocks, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=rpp_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.attn_rope_p_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.attn_rope_p_open]),
        domain_sponge=FMC.DOM_ROPE, min_s_bits=s_bits, B=p2_B,
    )

    st_hdr_r = 3 * n_vw
    nrm_hdr_r = n_vw + (menv.n_qk_words // 8)
    rp_hdr_r = menv.n_rope_words // 8

    exp_stq_idx = c_ta.ex * (c_nl.ex + Z.Ex.const(1)) + c_la.ex
    exp_stp_idx = c_taup.ex * (c_nl.ex + Z.Ex.const(1)) + c_la.ex
    exp_nrm_idx = c_nbase.ex + Z.Ex.const(2) * c_la.ex
    exp_rpq_idx = c_rbase.ex + c_ta.ex
    exp_rpp_idx = c_rbase.ex + c_taup.ex

    for tg_p, sp_p, cm_p, ci_p, ml_p, eidx, t_ex in (
        ("stq", sp_stq, c_stq_msg, c_stq_iacc, stq_ml, exp_stq_idx, c_ta.ex),
        ("stp", sp_stp, c_stp_msg, c_stp_iacc, stp_ml, exp_stp_idx, c_taup.ex),
    ):
        sp_a.zero(_view_p2_hdr(ci_p, sp_p, ml_p, s_a_vars) - eidx, tag=f"atn.{tg_p}_iacc")
        sp_a.zero(_view_p2_hdr(cm_p[0], sp_p, st_hdr_r, s_a_vars) - eidx, tag=f"atn.{tg_p}_h0")
        sp_a.zero(_view_p2_hdr(cm_p[1], sp_p, st_hdr_r, s_a_vars) - t_ex, tag=f"atn.{tg_p}_t")
        sp_a.zero(_view_p2_hdr(cm_p[2], sp_p, st_hdr_r, s_a_vars) - c_la.ex, tag=f"atn.{tg_p}_l")
        sp_a.zero(_view_p2_hdr(cm_p[6], sp_p, st_hdr_r, s_a_vars) - c_nexec.ex, tag=f"atn.{tg_p}_nx")
        sp_a.zero(_view_p2_hdr(cm_p[7], sp_p, st_hdr_r, s_a_vars) - c_nl.ex, tag=f"atn.{tg_p}_nl")

    sp_a.zero(_view_p2_hdr(c_nrm_iacc, sp_nrm, nrm_ml, s_a_vars) - exp_nrm_idx, tag="atn.nrm_iacc")
    sp_a.zero(_view_p2_hdr(c_nrm_msg[0], sp_nrm, nrm_hdr_r, s_a_vars) - exp_nrm_idx, tag="atn.nrm_h0")
    sp_a.zero(_view_p2_hdr(c_nrm_msg[1], sp_nrm, nrm_hdr_r, s_a_vars) - c_la.ex, tag="atn.nrm_l")
    sp_a.zero(_view_p2_hdr(c_nrm_msg[2], sp_nrm, nrm_hdr_r, s_a_vars), tag="atn.nrm_kind0")
    sp_a.zero(_view_p2_hdr(c_nrm_msg[4], sp_nrm, nrm_hdr_r, s_a_vars) - c_hqkn.ex, tag="atn.nrm_hqkn")

    for tg_r, sp_r, cm_r, ci_r, ml_r, eridx, pos_ex in (
        ("rpq", sp_rpq, c_rpq_msg, c_rpq_iacc, rpq_ml, exp_rpq_idx, c_ta.ex),
        ("rpp", sp_rpp, c_rpp_msg, c_rpp_iacc, rpp_ml, exp_rpp_idx, c_taup.ex),
    ):
        sp_a.zero(_view_p2_hdr(ci_r, sp_r, ml_r, s_a_vars) - eridx, tag=f"atn.{tg_r}_iacc")
        sp_a.zero(_view_p2_hdr(cm_r[0], sp_r, rp_hdr_r, s_a_vars) - eridx, tag=f"atn.{tg_r}_h0")
        sp_a.zero(_view_p2_hdr(cm_r[1], sp_r, rp_hdr_r, s_a_vars) - pos_ex, tag=f"atn.{tg_r}_pos")

    # 3. Unpack `h_in_q`, `h_mid_q`, `o_attn_q`, `h_in_p`, `gamma_in`, `x_q`, `x_p` & check both RMSNorms!
    sp_av = ctx.space("atn.vec", [("s", s_bits), ("k", k_bits)], padded=False, content=m_at * kt)
    hin_q_2d = np.stack([o["h_in"] for o in wit.attn_st_q_open])
    hmid_q_2d = np.stack([o["h_mid"] for o in wit.attn_st_q_open])
    oa_q_2d = np.stack([o["o_attn"] for o in wit.attn_st_q_open])
    hin_p_2d = np.stack([o["h_in"] for o in wit.attn_st_p_open])
    gam_in_2d = np.stack([o["gamma_main"] for o in wit.attn_norm_open])

    c_hinq, _, c_hinq_abs = LG.add_signed_i14_col(cir, sp_av, "hinq", hin_q_2d.reshape(-1))
    c_hmidq, _, c_hmidq_abs = LG.add_signed_i14_col(cir, sp_av, "hmidq", hmid_q_2d.reshape(-1), max_abs_bits=13)
    c_oaq, _, c_oaq_abs = LG.add_signed_i14_col(cir, sp_av, "oaq", oa_q_2d.reshape(-1), max_abs_bits=13)
    c_hinp, _, c_hinp_abs = LG.add_signed_i14_col(cir, sp_av, "hinp", hin_p_2d.reshape(-1))
    c_gamin, _, _ = LG.add_signed_i14_col(cir, sp_av, "gamin", gam_in_2d.reshape(-1))
    c_xq, _, c_xq_abs = LG.add_signed_i14_col(cir, sp_av, "xq", wit.attn_x_q.reshape(-1))
    c_xp, _, c_xp_abs = LG.add_signed_i14_col(cir, sp_av, "xp", wit.attn_x_p.reshape(-1))

    LG.add_positive_rmsnorm_check(
        cir, tag="atn.rmsq", n_items=m_at, sp_slot=sp_a, sp_vec=sp_av,
        c_hraw=c_hinq, hraw_2d=hin_q_2d, c_gamma=c_gamin, gamma_2d=gam_in_2d,
        c_xout=c_xq, xout_2d=wit.attn_x_q, v_alpha_item=v_aa,
    )
    LG.add_positive_rmsnorm_check(
        cir, tag="atn.rmsp", n_items=m_at, sp_slot=sp_a, sp_vec=sp_av,
        c_hraw=c_hinp, hraw_2d=hin_p_2d, c_gamma=c_gamin, gamma_2d=gam_in_2d,
        c_xout=c_xp, xout_2d=wit.attn_x_p, v_alpha_item=v_aa,
    )

    p10_fillers = []
    for tg_rl, c_col, sp_p, cm_p, roff, sl_3d in (
        ("atn.rlc_hinq", c_hinq, sp_stq, c_stq_msg, 0, stq_msgs[:, 0:n_vw, :]),
        ("atn.rlc_hmidq", c_hmidq, sp_stq, c_stq_msg, n_vw, stq_msgs[:, n_vw:2 * n_vw, :]),
        ("atn.rlc_oaq", c_oaq, sp_stq, c_stq_msg, 2 * n_vw, stq_msgs[:, 2 * n_vw:3 * n_vw, :]),
        ("atn.rlc_hinp", c_hinp, sp_stp, c_stp_msg, 0, stp_msgs[:, 0:n_vw, :]),
        ("atn.rlc_gamin", c_gamin, sp_nrm, c_nrm_msg, 0, nrm_msgs[:, 0:n_vw, :]),
    ):
        p10_fillers.append(LG.bind_packed_i15_to_sponge(
            cir, tag=tg_rl, n_items=m_at, sp_vec=sp_av, c_val=c_col,
            sp_p2=sp_p, c_p2_msg=cm_p, r_blk_offset=roff, n_blk=n_vw,
            v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
            p2_msgs_slice_3d=sl_3d,
        ))

    # 4. Open `W_q`, `W_k`, `W_v`, `W_o` from `model_id` & verify all 4 GEMMs!
    def _w_msgs(opens):
        words = FMC.encode_w_tile_words_batch(
            menv,
            np.stack([o["w_tile"].astype(np.int16) for o in opens]),
            np.array([o["leaf_idx"] for o in opens], dtype=np.int64),
            np.array([o["op_kind"] for o in opens], dtype=np.int64),
            np.array([o["layer"] for o in opens], dtype=np.int64),
            np.array([o["row_slice"] for o in opens], dtype=np.int64),
            np.array([o["k_chunk"] for o in opens], dtype=np.int64),
            np.array([o["ew_biased"] for o in opens], dtype=np.int64),
            np.array([o["fmt_code"] for o in opens], dtype=np.int64),
            np.array([o["s_k_chunks"] for o in opens], dtype=np.int64),
            np.stack([o["salt"] for o in opens]),
        )
        eb_arr, bias_arr = FMC.open_bias_fields(opens, menv.t_o)
        words = FMC.apply_attn_bias_words(menv, words, eb_arr, bias_arr)
        return words.reshape(len(opens), menv.n_w_blocks, 8)

    c_ltpl = sp_a.col("l_x_tpl", wit.attn_l * g.tiles_per_layer, phase=1)
    c_qsl = sp_a.col("qsl", wit.attn_q_hd * n_hd_sl_val + wit.attn_u_q, phase=1)
    c_kvsl = sp_a.col("kvsl", wit.attn_kv_hd * n_hd_sl_val + wit.attn_u_q, phase=1)
    sp_a.zero(c_ltpl.ex - c_la.ex * c_tpl.ex, tag="atn.ltpl_eq")
    sp_a.zero(c_qsl.ex - (c_qhd.ex * c_nhdsl.ex + c_uq.ex), tag="atn.qsl_eq")
    sp_a.zero(c_kvsl.ex - (c_kvhd.ex * c_nhdsl.ex + c_uq.ex), tag="atn.kvsl_eq")

    pow_fills = []
    ex_in_ex = _view_p2_hdr(c_nrm_msg[3], sp_nrm, nrm_hdr_r, s_a_vars)
    lf = _open_unified_layer(ctx, cir, env=env, wit=wit, sp_a=sp_a, s_a_vars=s_a_vars, c_la=c_la,
                             pub_model_id=pub_model_id, p2_B=p2_B)
    mla = _compile_unified_mla(
        ctx, cir, env=env, wit=wit, lf=lf, sp_a=sp_a, s_a_vars=s_a_vars, sp_av=sp_av, v_aa=v_aa,
        cfg_cols=cfg_cols, pub_model_id=pub_model_id, p2_B=p2_B, p10_fillers=p10_fillers, pow_fills=pow_fills,
        v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane, ch_gemm=ch_gemm, c_la=c_la, c_uq=c_uq,
        c_kvhd=c_kvhd, c_ltpl=c_ltpl, c_koff=c_koff, c_voff=c_voff, c_kvsl=c_kvsl, c_xq=c_xq, c_xp=c_xp,
        ex_in_ex=ex_in_ex, w_msgs_fn=_w_msgs)

    w_hdr_r = menv.n_w_data_blocks
    w_regs = {}
    # GQA / MLA producer specs are muxed by the private `attn_kind` cfg bit inside `_compile_unified_mla`.
    w_specs = [
        ("wq", wit.attn_wq_open, c_qoff, c_qsl, mla["q"]["op"]),
        ("wk", wit.attn_wk_open, mla["k"]["off"], mla["k"]["rs"], mla["k"]["op"]),
        ("wv", wit.attn_wv_open, mla["v"]["off"], mla["v"]["rs"], mla["v"]["op"]),
        ("wo", wit.attn_wo_open, c_ooff, c_ro, Z.Ex.const(FMC.OP_O)),
    ]
    for nm_w, opens, off_c, rs_c, op_code in w_specs:
        wm = _w_msgs(opens)
        sp_w, _, cw_m, _, cw_i, w_ml = P2M.add_sponge_merkle_openings_region(
            ctx, f"atn.p2{nm_w}", n_items=m_at, n_sponge_blocks=menv.n_w_blocks, tree_depth=menv.weight_tree_depth,
            root_pub_atoms=pub_model_id, msg_words_3d=wm,
            siblings_3d=np.stack([o["siblings"] for o in opens]),
            dir_bits_2d=np.stack([o["dir_bits"] for o in opens]),
            domain_sponge=FMC.DOM_W_TILE, min_s_bits=s_bits, B=p2_B,
        )
        exp_wi = c_ltpl.ex + off_c.ex + rs_c.ex
        sp_a.zero(_view_p2_hdr(cw_i, sp_w, w_ml, s_a_vars) - exp_wi, tag=f"atn.{nm_w}_iacc")
        sp_a.zero(_view_p2_hdr(cw_m[0], sp_w, w_hdr_r, s_a_vars) - exp_wi, tag=f"atn.{nm_w}_h0")
        sp_a.zero(_view_p2_hdr(cw_m[1], sp_w, w_hdr_r, s_a_vars) - op_code, tag=f"atn.{nm_w}_op")
        sp_a.zero(_view_p2_hdr(cw_m[2], sp_w, w_hdr_r, s_a_vars) - c_la.ex, tag=f"atn.{nm_w}_l")
        sp_a.zero(_view_p2_hdr(cw_m[3], sp_w, w_hdr_r, s_a_vars) - rs_c.ex, tag=f"atn.{nm_w}_rs")
        sp_a.zero(_view_p2_hdr(cw_m[4], sp_w, w_hdr_r, s_a_vars), tag=f"atn.{nm_w}_kc0")
        eb_arr_w, bias_arr_w = FMC.open_bias_fields(opens, t_o)
        w_regs[nm_w] = (sp_w, cw_m, wm, np.stack([o["w_tile"] for o in opens]), eb_arr_w, bias_arr_w)

    gx = {k_: mla[k_]["x"] for k_ in ("q", "k", "v")}
    sp_wq_mac, sp_wq_row, c_wq_v, _, c_wq_cen, _, wq_cen_q, _ = LG.add_gemm_tiles_check(
        ctx, cir, name="atn.wq", n_items=m_at, t_o=t_o, k_tile=kt,
        w_tiles_3d=w_regs["wq"][3], sp_x=sp_av, c_x=gx["q"][0], c_xabs=gx["q"][1],
        x_2d=gx["q"][2], y_obs_2d=None, v_alpha_row=v_arow,
    )
    sp_wk_mac, sp_wk_row, c_wk_v, _, c_wk_cen, _, wk_cen_q, _ = LG.add_gemm_tiles_check(
        ctx, cir, name="atn.wk", n_items=m_at, t_o=t_o, k_tile=kt,
        w_tiles_3d=w_regs["wk"][3], sp_x=sp_av, c_x=gx["k"][0], c_xabs=gx["k"][1],
        x_2d=gx["k"][2], y_obs_2d=None, v_alpha_row=v_arow,
    )
    sp_wv_mac, sp_wv_row, c_wv_v, c_vp_obs, _, _, _, _ = LG.add_gemm_tiles_check(
        ctx, cir, name="atn.wv", n_items=m_at, t_o=t_o, k_tile=kt,
        w_tiles_3d=w_regs["wv"][3], sp_x=sp_av, c_x=gx["v"][0], c_xabs=gx["v"][1],
        x_2d=gx["v"][2], y_obs_2d=wit.attn_v_prod_sl, v_alpha_row=v_arow,
    )
    sp_wo_mac, sp_wo_row, c_wo_v, c_yo_obs, _, _, _, _ = LG.add_gemm_tiles_check(
        ctx, cir, name="atn.wo", n_items=m_at, t_o=t_o, k_tile=kt,
        w_tiles_3d=w_regs["wo"][3], sp_x=sp_av, c_x=c_oaq, c_xabs=c_oaq_abs,
        x_2d=oa_q_2d, y_obs_2d=wit.attn_yo_obs, v_alpha_row=v_arow,
    )
    for nm_w, sp_m3, cw_col in (
        ("wq", sp_wq_mac, c_wq_v), ("wk", sp_wk_mac, c_wk_v),
        ("wv", sp_wv_mac, c_wv_v), ("wo", sp_wo_mac, c_wo_v),
    ):
        sp_w, cw_m, wm = w_regs[nm_w][:3]
        p10_fillers.append(LG.bind_packed_i15_to_sponge(
            cir, tag=f"atn.rlc_{nm_w}", n_items=m_at, sp_vec=_FlatMacSpace(sp_m3), c_val=cw_col,
            sp_p2=sp_w, c_p2_msg=cw_m, r_blk_offset=0, n_blk=menv.n_w_data_blocks,
            v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
            p2_msgs_slice_3d=wm[:, :menv.n_w_data_blocks, :],
        ))

    # 5. Head-space `(s, d)` (`m_at × hd_max`): `q_raw -> q_norm -> RoPE(t_a) -> q_post`
    #    & `k_raw -> k_norm -> RoPE(tau_p) -> k_post`!
    sp_hd = ctx.space("atn.hd", [("s", s_bits), ("k", hd_bits)], padded=False, content=m_at * hd_max)
    qgam_2d = np.stack([o["q_gamma"] for o in wit.attn_norm_open])
    kgam_2d = np.stack([o["k_gamma"] for o in wit.attn_norm_open])
    rcos_q_2d = np.stack([o["cos_q13"] for o in wit.attn_rope_q_open])
    rsin_q_2d = np.stack([o["sin_q13"] for o in wit.attn_rope_q_open])
    rcos_p_2d = np.stack([o["cos_q13"] for o in wit.attn_rope_p_open])
    rsin_p_2d = np.stack([o["sin_q13"] for o in wit.attn_rope_p_open])

    c_qr, _, c_qr_abs = LG.add_signed_i14_col(cir, sp_hd, "qraw", wit.attn_q_raw_hd.reshape(-1), max_abs_bits=13)
    c_kr, _, c_kr_abs = LG.add_signed_i14_col(cir, sp_hd, "kraw", wit.attn_k_raw_hd.reshape(-1), max_abs_bits=13)
    c_qg, _, _ = LG.add_signed_i14_col(cir, sp_hd, "qgam", qgam_2d.reshape(-1))
    c_kg, _, _ = LG.add_signed_i14_col(cir, sp_hd, "kgam", kgam_2d.reshape(-1))
    c_qn, _, _ = LG.add_signed_i14_col(cir, sp_hd, "qnorm", wit.attn_q_norm_hd.reshape(-1))
    c_kn, _, _ = LG.add_signed_i14_col(cir, sp_hd, "knorm", wit.attn_k_norm_hd.reshape(-1))
    c_qp, _, _ = LG.add_signed_i14_col(cir, sp_hd, "qpost", wit.attn_q_post_hd.reshape(-1))
    c_kp, _, _ = LG.add_signed_i14_col(cir, sp_hd, "kpost", wit.attn_k_post_hd.reshape(-1))
    c_cosq, _, _ = LG.add_signed_i14_col(cir, sp_hd, "cosq", rcos_q_2d.reshape(-1))
    c_sinq, _, _ = LG.add_signed_i14_col(cir, sp_hd, "sinq", rsin_q_2d.reshape(-1))
    c_cosp, _, _ = LG.add_signed_i14_col(cir, sp_hd, "cosp", rcos_p_2d.reshape(-1))
    c_sinp, _, _ = LG.add_signed_i14_col(cir, sp_hd, "sinp", rsin_p_2d.reshape(-1))

    # Bind `(q_gamma, k_gamma)` (`2 * hd_max` scalars) & `(cos, sin)` (`2 * hd_max` scalars) to `p2nrm`, `p2rpq`, `p2rpp`!
    sp_hd2 = ctx.space("atn.hd2", [("s", s_bits), ("k", max(5, hd_bits + 1))], padded=False, content=m_at * max(32, 2 * hd_max))
    w_hd2 = 1 << sp_hd2.axes[1][1]
    def _pad_pair_2d(a2d, b2d):
        cat = np.concatenate([a2d, b2d], axis=1)
        out = np.zeros((m_at, w_hd2), dtype=np.int64)
        out[:, :cat.shape[1]] = cat
        return out

    qkg_pad = _pad_pair_2d(qgam_2d, kgam_2d)
    rpq_pad = _pad_pair_2d(rcos_q_2d, rsin_q_2d)
    rpp_pad = _pad_pair_2d(rcos_p_2d, rsin_p_2d)
    c_qkg_p, _, _ = LG.add_signed_i14_col(cir, sp_hd2, "qkg", qkg_pad.reshape(-1))
    c_rpq_p, _, _ = LG.add_signed_i14_col(cir, sp_hd2, "rpq", rpq_pad.reshape(-1))
    c_rpp_p, _, _ = LG.add_signed_i14_col(cir, sp_hd2, "rpp", rpp_pad.reshape(-1))

    # Link `sp_hd` (`0..hd_max-1` and `hd_max..2*hd_max-1`) directly to `sp_hd2`!
    hd_k_vars = sp_hd.vars("k")
    hd_s_vars = sp_hd.vars("s")
    rem_pad_bits = sp_hd2.axes[1][1] - hd_bits - 1
    lo_half_vmap = hd_k_vars + [("const", 0)] + [("const", 0)] * rem_pad_bits + hd_s_vars
    hi_half_vmap = hd_k_vars + [("const", 1)] + [("const", 0)] * rem_pad_bits + hd_s_vars
    for c_lo, c_hi, c_pair, tg_pr in (
        (c_qg, c_kg, c_qkg_p, "atn.qkg_link"),
        (c_cosq, c_sinq, c_rpq_p, "atn.rpq_link"),
        (c_cosp, c_sinp, c_rpp_p, "atn.rpp_link"),
    ):
        sp_hd.zero(c_lo.ex - Z.Ex.atom(Z.View(c_pair.vec, varmap=lo_half_vmap)), tag=f"{tg_pr}.lo")
        sp_hd.zero(c_hi.ex - Z.Ex.atom(Z.View(c_pair.vec, varmap=hi_half_vmap)), tag=f"{tg_pr}.hi")

    n_qk_blk = menv.n_qk_words // 8
    n_rp_blk = menv.n_rope_words // 8
    p10_fillers.append(LG.bind_packed_i15_to_sponge(
        cir, tag="atn.rlc_qkg", n_items=m_at, sp_vec=sp_hd2, c_val=c_qkg_p,
        sp_p2=sp_nrm, c_p2_msg=c_nrm_msg, r_blk_offset=n_vw, n_blk=n_qk_blk,
        v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=nrm_msgs[:, n_vw:n_vw + n_qk_blk, :],
    ))
    p10_fillers.append(LG.bind_packed_i15_to_sponge(
        cir, tag="atn.rlc_rpq", n_items=m_at, sp_vec=sp_hd2, c_val=c_rpq_p,
        sp_p2=sp_rpq, c_p2_msg=c_rpq_msg, r_blk_offset=0, n_blk=n_rp_blk,
        v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=rpq_msgs[:, :n_rp_blk, :],
    ))
    p10_fillers.append(LG.bind_packed_i15_to_sponge(
        cir, tag="atn.rlc_rpp", n_items=m_at, sp_vec=sp_hd2, c_val=c_rpp_p,
        sp_p2=sp_rpp, c_p2_msg=c_rpp_msg, r_blk_offset=0, n_blk=n_rp_blk,
        v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=rpp_msgs[:, :n_rp_blk, :],
    ))

    # QK-Norm check (`c_hqkn` gated: `1` = RMSNorm, `0` = bypass `q_norm == q_raw`)
    hqkn_arr = np.full(m_at, g.has_qk_norm, dtype=np.uint8)
    sp_a.zero(c_hqkn.ex * (c_hqkn.ex - Z.Ex.const(1)), tag="atn.hqkn_bool")
    LG.add_positive_rmsnorm_check(
        cir, tag="atn.qkn_q", n_items=m_at, sp_slot=sp_a, sp_vec=sp_hd,
        c_hraw=c_qr, hraw_2d=wit.attn_q_raw_hd, c_gamma=c_qg, gamma_2d=qgam_2d,
        c_xout=c_qn, xout_2d=wit.attn_q_norm_hd, v_alpha_item=v_aa,
        c_is_active=c_hqkn, is_active_1d=hqkn_arr,
    )
    LG.add_positive_rmsnorm_check(
        cir, tag="atn.qkn_k", n_items=m_at, sp_slot=sp_a, sp_vec=sp_hd,
        c_hraw=c_kr, hraw_2d=wit.attn_k_raw_hd, c_gamma=c_kg, gamma_2d=kgam_2d,
        c_xout=c_kn, xout_2d=wit.attn_k_norm_hd, v_alpha_item=v_aa,
        c_is_active=c_hqkn, is_active_1d=hqkn_arr,
    )

    # Extract `u_q`-slice of `q_raw_hd` & `k_raw_hd` and bind to `cen_wq` & `cen_wk`!
    n_hd_max_sl = hd_max // t_o
    qr_3d = wit.attn_q_raw_hd.reshape(m_at, n_hd_max_sl, t_o)
    kr_3d = wit.attn_k_raw_hd.reshape(m_at, n_hd_max_sl, t_o)
    sp_qk_sl, [c_qr_sl, c_kr_sl] = LG.add_onehot_slice_extract(
        ctx, cir, name="atn.qksl", n_items=m_at, n_slices=n_hd_max_sl, slice_w=t_o,
        sp_vec=sp_hd, c_vec_cols=[c_qr, c_kr], vec_arrays_3d=[qr_3d, kr_3d],
        sp_slot=sp_a, c_ridx=c_uq, ridx_1d=wit.attn_u_q, v_alpha_item=v_aa, v_alpha_out=v_arow,
    )
    c_eqrb = sp_a.col("eqrb", wit.attn_eqr_b, phase=1)
    c_ekrb = sp_a.col("ekrb", wit.attn_ekr_b, phase=1)
    LG.range_check_exact_bits(cir, sp_a, "atn.eqrb", c_eqrb, wit.attn_eqr_b, 7)
    LG.range_check_exact_bits(cir, sp_a, "atn.ekrb", c_ekrb, wit.attn_ekr_b, 7)

    ex_in_b = np.array([o["e_x_biased"] for o in wit.attn_norm_open], dtype=np.int64)
    ew_q_b = np.array([o["ew_biased"] for o in wit.attn_wq_open], dtype=np.int64)
    ew_k_b = np.array([o["ew_biased"] for o in wit.attn_wk_open], dtype=np.int64)
    exq_b, exk_b, exv_b = (np.asarray(mla[k_]["e"][1], dtype=np.int64) for k_ in ("q", "k", "v"))
    exq_ex, exk_ex, exv_ex = (mla[k_]["e"][0].ex for k_ in ("q", "k", "v"))
    ewq_cen_b = ew_q_b + exq_b - FMC.SCALE_EXP_BIAS - 10
    ewk_cen_b = ew_k_b + exk_b - FMC.SCALE_EXP_BIAS - 10
    ewq_cen_ex = _view_p2_hdr(w_regs["wq"][1][5], w_regs["wq"][0], w_hdr_r, s_a_vars) + exq_ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10)
    ewk_cen_ex = _view_p2_hdr(w_regs["wk"][1][5], w_regs["wk"][0], w_hdr_r, s_a_vars) + exk_ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10)

    wq_cen_on_sl = sp_qk_sl.col("wq_cen", wq_cen_q.reshape(-1), phase=1)
    wk_cen_on_sl = sp_qk_sl.col("wk_cen", wk_cen_q.reshape(-1), phase=1)
    sp_qk_sl.zero(wq_cen_on_sl.ex - Z.Ex.atom(Z.View(c_wq_cen.vec, varmap=sp_qk_sl.vars("o") + sp_qk_sl.vars("s"))), tag="atn.wqc_eq")
    sp_qk_sl.zero(wk_cen_on_sl.ex - Z.Ex.atom(Z.View(c_wk_cen.vec, varmap=sp_qk_sl.vars("o") + sp_qk_sl.vars("s"))), tag="atn.wkc_eq")
    qk_tol_a = 32 if kt >= 1024 else 64
    qk_tol_b = 96 if kt >= 1024 else 256
    # Optional QKV bias (`y == W @ x + bias`): `hb == (eb_word != 0)` unique per tile, bias welded to leaf words!
    salt_blk_r = w_hdr_r + 1
    bias_hb = {}
    for nm_w in ("wq", "wk", "wv"):
        sp_w, cw_m, _wm, _tl, eb_arr, bias_arr = w_regs[nm_w]
        eb_ex = _view_p2_hdr(cw_m[FMC.W_BIAS_EB_LANE], sp_w, salt_blk_r, s_a_vars)
        c_hb, hb_arr = _add_is_nonzero(sp_a, f"atn.{nm_w}_hb", eb_ex, eb_arr)
        bias_hb[nm_w] = (eb_ex, c_hb, hb_arr, eb_arr, bias_arr)
    for nm_w, sp_r_b, c_a_sl, a_sl_2d, e_a_1d, e_a_ex, c_cen_sl, cen_2d, e_b_1d, e_b_ex in (
        ("wq", sp_qk_sl, c_qr_sl, np.array([qr_3d[s, wit.attn_u_q[s]] for s in range(m_at)]),
         wit.attn_eqr_b, c_eqrb.ex, wq_cen_on_sl, wq_cen_q, ewq_cen_b, ewq_cen_ex),
        ("wk", sp_qk_sl, c_kr_sl, np.array([kr_3d[s, wit.attn_u_q[s]] for s in range(m_at)]),
         wit.attn_ekr_b, c_ekrb.ex, wk_cen_on_sl, wk_cen_q, ewk_cen_b, ewk_cen_ex),
    ):
        sp_w, cw_m = w_regs[nm_w][0], w_regs[nm_w][1]
        eb_ex, c_hb, hb_arr, eb_arr, bias_arr = bias_hb[nm_w]
        c_bias = _bind_bias_row_to_leaf(
            cir, tag=f"atn.{nm_w}", sp_slot=sp_a, s_slot_vars=s_a_vars, sp_row=sp_r_b, t_o=t_o,
            bias_2d=bias_arr, sp_p2=sp_w, c_p2_msg=cw_m, salt_blk_r=salt_blk_r, c_hb=c_hb,
        )
        _add_dyadic_pair_bias_eq(
            cir, tag="atn.qr_wq" if nm_w == "wq" else "atn.kr_wk", sp_slot=sp_a, sp_row=sp_r_b,
            e_a_1d=e_a_1d, e_b_1d=e_b_1d, e_cw_1d=eb_arr, hb_1d=hb_arr,
            e_a_ex=e_a_ex, e_b_ex=e_b_ex, e_cw_ex=eb_ex, c_hb=c_hb,
            c_a=c_a_sl, a_2d=a_sl_2d, c_b=c_cen_sl, b_2d=cen_2d, c_c=c_bias, c_2d=bias_arr,
            tol_a=qk_tol_a, tol_b=qk_tol_b,
        )

    # Adjacent-pair RoPE check on `sp_hd` (`b0 == 0` checks `(2*p, 2*p+1)` simultaneously, 100% live vars!)
    ROPE_TOL = 96 * FMC.ROPE_SCALE  # covers BF16 Q/K/RoPE rounding (<= ~32-48 units) cleanly!
    b0_hd = Z.Ex.atom(Z.IndexP([sp_hd.vars("k")[0]], 1))
    is_even = Z.Ex.const(1) - b0_hd
    even_mask = (np.arange(m_at * hd_max) % 2 == 0)
    for tg_rp, c_in, c_out, c_cs, c_sn, arr_in, arr_out, arr_cs, arr_sn in (
        ("atn.rope_q", c_qn, c_qp, c_cosq, c_sinq, wit.attn_q_norm_hd, wit.attn_q_post_hd, rcos_q_2d, rsin_q_2d),
        ("atn.rope_k", c_kn, c_kp, c_cosp, c_sinp, wit.attn_k_norm_hd, wit.attn_k_post_hd, rcos_p_2d, rsin_p_2d),
    ):
        fi = arr_in.reshape(-1)
        fo = arr_out.reshape(-1)
        fc = arr_cs.reshape(-1)
        fs = arr_sn.reshape(-1)
        fi_nxt = np.roll(fi, -1)
        fo_nxt = np.roll(fo, -1)
        err_re = np.where(even_mask, FMC.ROPE_SCALE * fo - (fi * fc - fi_nxt * fs), 0).astype(np.int64)
        err_im = np.where(even_mask, FMC.ROPE_SCALE * fo_nxt - (fi_nxt * fc + fi * fs), 0).astype(np.int64)
        rsp_re = np.where(even_mask, ROPE_TOL + err_re, 0).astype(np.int64)
        rsm_re = np.where(even_mask, ROPE_TOL - err_re, 0).astype(np.int64)
        rsp_im = np.where(even_mask, ROPE_TOL + err_im, 0).astype(np.int64)
        rsm_im = np.where(even_mask, ROPE_TOL - err_im, 0).astype(np.int64)
        if not Z.FORCE and (int(rsp_re.min()) < 0 or int(rsm_re.min()) < 0 or int(rsp_im.min()) < 0 or int(rsm_im.min()) < 0):
            raise Z.ProofError(f"{tg_rp}: RoPE enclosure violated")
        c_pre = sp_hd.col(f"{tg_rp}.pre", rsp_re, phase=1)
        c_mre = sp_hd.col(f"{tg_rp}.mre", rsm_re, phase=1)
        c_pim = sp_hd.col(f"{tg_rp}.pim", rsp_im, phase=1)
        c_mim = sp_hd.col(f"{tg_rp}.mim", rsm_im, phase=1)
        re_rhs = c_in.ex * c_cs.ex - c_in.on(sp_hd, shift=1) * c_sn.ex
        im_rhs = c_in.on(sp_hd, shift=1) * c_cs.ex + c_in.ex * c_sn.ex
        sp_hd.zero(is_even * (c_pre.ex - (Z.Ex.const(ROPE_TOL) + Z.Ex.const(FMC.ROPE_SCALE) * c_out.ex - re_rhs)), tag=f"{tg_rp}.re_p")
        sp_hd.zero(is_even * (c_mre.ex - (Z.Ex.const(ROPE_TOL) - Z.Ex.const(FMC.ROPE_SCALE) * c_out.ex + re_rhs)), tag=f"{tg_rp}.re_m")
        sp_hd.zero(is_even * (c_pim.ex - (Z.Ex.const(ROPE_TOL) + Z.Ex.const(FMC.ROPE_SCALE) * c_out.on(sp_hd, shift=1) - im_rhs)), tag=f"{tg_rp}.im_p")
        sp_hd.zero(is_even * (c_mim.ex - (Z.Ex.const(ROPE_TOL) - Z.Ex.const(FMC.ROPE_SCALE) * c_out.on(sp_hd, shift=1) + im_rhs)), tag=f"{tg_rp}.im_m")
        for nm_z, cc_z, arr_z in (("pre", c_pre, rsp_re), ("mre", c_mre, rsm_re), ("pim", c_pim, rsp_im), ("mim", c_mim, rsm_im)):
            sp_hd.zero(b0_hd * cc_z.ex, tag=f"{tg_rp}.{nm_z}_zoff")
            LG.range_check(cir, sp_hd, f"{tg_rp}.{nm_z}", cc_z, arr_z, LG.N_LIMBS_U28)

    # 6. Open ALL `n_kv_pages_max` KV pages from Quadrant `(1, 0)` + `LSE(t_a, l_a)` from Quadrant `(1, 1)`!
    n_kv_items = m_at * n_pages
    s_kv_bits = s_kv_s + p_bits
    kv_flat = [wit.attn_kv_pages_open[s][p] for s in range(m_at) for p in range(n_pages)]
    kv_msgs = FTC.encode_kv_page_words_batch(
        env,
        np.array([o["leaf_idx"] for o in kv_flat], dtype=np.int64),
        np.array([o["p"] for o in kv_flat], dtype=np.int64),
        np.array([o["l"] for o in kv_flat], dtype=np.int64),
        np.array([o["kv_hd"] for o in kv_flat], dtype=np.int64),
        np.stack([o["k_page"].astype(np.int16) for o in kv_flat]),
        np.stack([o["v_page"].astype(np.int16) for o in kv_flat]),
        np.array([o["ek_b"] for o in kv_flat], dtype=np.int64),
        np.array([o["ev_b"] for o in kv_flat], dtype=np.int64),
        np.stack([o["salt"] for o in kv_flat]),
    ).reshape(n_kv_items, env.n_kv_page_blocks, 8)

    sp_p2kv, _, c_kv_msg, _, c_kv_iacc, kv_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2kv", n_items=n_kv_items, n_sponge_blocks=env.n_kv_page_blocks, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_trace_root, msg_words_3d=kv_msgs,
        siblings_3d=np.stack([o["siblings"] for o in kv_flat]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in kv_flat]),
        domain_sponge=FTC.DOM_TR_KV, fixed_top_bits=(1, 0), min_s_bits=s_kv_bits, B=p2_B,
    )
    v_akv = LG.add_pow_vec(cir, "atn.alpha_kv", s_kv_bits, n_kv_items, ch_gemm)

    sp_kv_sl = ctx.space("atn.kvsl", [("s", s_kv_bits)], padded=False, content=n_kv_items)
    kv_s_vars = sp_kv_sl.vars("s")
    slot_on_kv = (kv_s_vars[p_bits:] if p_bits > 0 else kv_s_vars) + s_kv_pad
    p_idx_ex = Z.Ex.atom(Z.IndexP(kv_s_vars[:p_bits], 1)) if p_bits > 0 else Z.Ex.const(0)
    la_kv = Z.Ex.atom(Z.View(c_la.vec, varmap=slot_on_kv))
    nl_kv = Z.Ex.atom(Z.View(c_nl.vec, varmap=slot_on_kv))
    nkv_kv = Z.Ex.atom(Z.View(c_nkv.vec, varmap=slot_on_kv))
    kvhd_kv = Z.Ex.atom(Z.View(c_kvhd.vec, varmap=slot_on_kv))
    c_pl_kv = sp_kv_sl.col("pl", np.array([o["p"] * g.n_layers + o["l"] for o in kv_flat], dtype=np.int64), phase=1)
    sp_kv_sl.zero(c_pl_kv.ex - (p_idx_ex * nl_kv + la_kv), tag="atn.kv_pl_eq")
    exp_kv_idx = Z.Ex.const((2 * quarter) % P) + c_pl_kv.ex * nkv_kv + kvhd_kv
    kv_hdr_r = env.n_kv_page_words // 8
    sp_kv_sl.zero(_view_p2_hdr(c_kv_iacc, sp_p2kv, kv_ml, kv_s_vars) - exp_kv_idx, tag="atn.kv_iacc")
    sp_kv_sl.zero(_view_p2_hdr(c_kv_msg[0], sp_p2kv, kv_hdr_r, kv_s_vars) - exp_kv_idx, tag="atn.kv_h0")
    sp_kv_sl.zero(_view_p2_hdr(c_kv_msg[1], sp_p2kv, kv_hdr_r, kv_s_vars) - p_idx_ex, tag="atn.kv_p")
    sp_kv_sl.zero(_view_p2_hdr(c_kv_msg[2], sp_p2kv, kv_hdr_r, kv_s_vars) - la_kv, tag="atn.kv_l")
    sp_kv_sl.zero(_view_p2_hdr(c_kv_msg[3], sp_p2kv, kv_hdr_r, kv_s_vars) - kvhd_kv, tag="atn.kv_hd")

    # Enforce constant `(ek_b, ev_b)` across all pages of a slot; `K_page` uses full 14-bit `ek_b` welded to `k_post` at `ek_rope_b`!
    ek_s_arr = np.array([wit.attn_kv_pages_open[s][0]["ek_b"] for s in range(m_at)], dtype=np.int64)
    ev_s_arr = np.array([wit.attn_kv_pages_open[s][0]["ev_b"] for s in range(m_at)], dtype=np.int64)
    eq_nrm_arr = np.array([o["e_q_biased"] for o in wit.attn_norm_open], dtype=np.int64)
    ek_nrm_arr = np.array([o["e_k_biased"] for o in wit.attn_norm_open], dtype=np.int64)
    eq_s_arr = np.where(hqkn_arr == 1, eq_nrm_arr, ek_s_arr).astype(np.int64)
    ek_rope_arr = np.where(hqkn_arr == 1, ek_nrm_arr, ek_s_arr).astype(np.int64)
    c_eks = sp_a.col("ek_b", ek_s_arr, phase=1)
    c_evs = sp_a.col("ev_b", ev_s_arr, phase=1)
    c_eqs = sp_a.col("eq_b", eq_s_arr, phase=1)
    eq_nrm_ex = _view_p2_hdr(c_nrm_msg[5], sp_nrm, nrm_hdr_r, s_a_vars)
    ek_nrm_ex = _view_p2_hdr(c_nrm_msg[6], sp_nrm, nrm_hdr_r, s_a_vars)
    ek_rope_ex = c_hqkn.ex * ek_nrm_ex + (Z.Ex.const(1) - c_hqkn.ex) * c_eks.ex
    sp_a.zero(c_eqs.ex - (c_hqkn.ex * eq_nrm_ex + (Z.Ex.const(1) - c_hqkn.ex) * c_eks.ex), tag="atn.eq_s_eq")
    sp_kv_sl.zero(_view_p2_hdr(c_kv_msg[4], sp_p2kv, kv_hdr_r, kv_s_vars) - Z.Ex.atom(Z.View(c_eks.vec, varmap=slot_on_kv)), tag="atn.kv_ek_eq")
    sp_kv_sl.zero(_view_p2_hdr(c_kv_msg[5], sp_p2kv, kv_hdr_r, kv_s_vars) - Z.Ex.atom(Z.View(c_evs.vec, varmap=slot_on_kv)), tag="atn.kv_ev_eq")

    # Unpack ALL `(K_all, V_all)` directly on `sp_amac` (`m_at × t_pad × hd_max`) & bind to `sp_p2kv` (no 2x `atn.kvi`!)
    k_all_3d = np.stack([np.concatenate([o["k_page"] for o in wit.attn_kv_pages_open[s]], axis=0) for s in range(m_at)])
    v_all_3d = np.stack([np.concatenate([o["v_page"] for o in wit.attn_kv_pages_open[s]], axis=0) for s in range(m_at)])
    sp_amac = ctx.space("atn.amac", [("s", s_kv_s), ("tau", tau_bits), ("d", hd_bits)], padded=False, content=m_at * t_pad * hd_max)
    am_d = sp_amac.vars("d")
    am_tau = sp_amac.vars("tau")
    am_s = sp_amac.vars("s")
    am_s_on_a = am_s + s_kv_pad
    c_k_all, _, c_k_abs = LG.add_signed_i14_col(cir, sp_amac, "k", k_all_3d.reshape(-1), max_abs_bits=13)
    c_v_all, _, c_v_abs = LG.add_signed_i14_col(cir, sp_amac, "v", v_all_3d.reshape(-1), max_abs_bits=13)
    p10_fillers.append(LG.bind_packed_kv_pair_to_sponge(
        cir, tag="atn.rlc_kv", n_items=n_kv_items, sp_amac=sp_amac, c_k=c_k_all, c_v=c_v_all,
        sp_p2=sp_p2kv, c_p2_msg=c_kv_msg, r_blk_offset=0, n_blk=env.n_kv_page_words // 8,
        v_alpha_item=v_akv, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=kv_msgs[:, :env.n_kv_page_words // 8, :],
    ))

    # Enforce canonical dyadic exponents on `V_all` (`ev_b`), `K_all` (`ek_b`), `q_raw_hd` (`eqr_b`), & `k_raw_hd` (`ekr_b`)!
    am_tau_ex = Z.Ex.atom(Z.IndexP(am_tau, 1))
    am_d_ex = Z.Ex.atom(Z.IndexP(am_d, 1))
    am_ind0 = sp_amac.ind(tau=0, d=0)
    tau_grid_amac = np.broadcast_to(np.arange(t_pad, dtype=np.int64)[None, :, None], (m_at, t_pad, hd_max)).reshape(m_at, t_pad * hd_max)
    d_grid_amac = np.broadcast_to(np.arange(hd_max, dtype=np.int64)[None, None, :], (m_at, t_pad, hd_max)).reshape(m_at, t_pad * hd_max)
    nexec_a = np.full(m_at, tok_bounds["n_exec"], dtype=np.int64)
    hd_a = np.full(m_at, g.head_dim, dtype=np.int64)
    kv_coord_bounds = [
        ("tau", am_tau_ex, tau_grid_amac, c_nexec.ex, nexec_a, max(env.tok_bits, tau_bits)),
        ("d", am_d_ex, d_grid_amac, c_hd.ex, hd_a, max(7, hd_bits)),
    ]
    LG.add_canonical_dyadic_scale_check(
        cir, tag="atn.ev_can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_amac,
        slot_vmap_on_vec=am_s_on_a, ind0_on_vec=am_ind0,
        abs_ex_on_vec=c_v_abs.ex,
        abs_2d=np.abs(v_all_3d.astype(np.int64)).reshape(m_at, t_pad * hd_max),
        e_b_1d=ev_s_arr, e_b_ex=c_evs.ex, e_min_b=48, e_max_b=80, min_canonical_mag=4096,
        v_alpha_item=v_aa, coord_bounds=kv_coord_bounds,
    )
    LG.add_canonical_dyadic_scale_check(
        cir, tag="atn.ek_can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_amac,
        slot_vmap_on_vec=am_s_on_a, ind0_on_vec=am_ind0,
        abs_ex_on_vec=c_k_abs.ex,
        abs_2d=np.abs(k_all_3d.astype(np.int64)).reshape(m_at, t_pad * hd_max),
        e_b_1d=ek_s_arr, e_b_ex=c_eks.ex, e_min_b=48, e_max_b=80, min_canonical_mag=4096,
        v_alpha_item=v_aa, coord_bounds=kv_coord_bounds, c_gate=c_hqkn, gate_1d=hqkn_arr,
    )
    hd_d_ex = Z.Ex.atom(Z.IndexP(sp_hd.vars("k"), 1))
    d_grid_hd = np.broadcast_to(np.arange(hd_max, dtype=np.int64)[None, :], (m_at, hd_max))
    hd_coord_bounds = [("d", hd_d_ex, d_grid_hd, c_hd.ex, hd_a, max(7, hd_bits))]
    c_hd_act = LG.add_prefix_zero_pad_check(
        cir, sp_hd, tag="atn.hd_pad",
        coord_ex=hd_d_ex, coord_vals_1d=d_grid_hd.reshape(-1),
        bound_ex_on_vec=Z.Ex.atom(Z.View(c_hd.vec, varmap=sp_hd.vars("s"))),
        bound_vals_1d=np.repeat(hd_a, hd_max),
        max_bits=max(8, hd_bits + 1),
        zero_cols=[("qr", c_qr), ("kr", c_kr), ("qn", c_qn), ("kn", c_kn), ("qp", c_qp), ("kp", c_kp)],
    )
    sp_amac.zero(
        (Z.Ex.const(1) - Z.Ex.atom(Z.View(c_hd_act.vec, varmap=am_d + am_s_on_a))) * c_k_all.ex,
        tag="atn.kall_dpad",
    )
    sp_amac.zero(
        (Z.Ex.const(1) - Z.Ex.atom(Z.View(c_hd_act.vec, varmap=am_d + am_s_on_a))) * c_v_all.ex,
        tag="atn.vall_dpad",
    )
    LG.add_canonical_dyadic_scale_check(
        cir, tag="atn.eqr_can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_hd,
        slot_vmap_on_vec=sp_hd.vars("s"), ind0_on_vec=sp_hd.ind(k=0),
        abs_ex_on_vec=c_qr_abs.ex, abs_2d=np.abs(wit.attn_q_raw_hd.astype(np.int64)),
        e_b_1d=wit.attn_eqr_b, e_b_ex=c_eqrb.ex, e_min_b=40, e_max_b=88, min_canonical_mag=2048,
        v_alpha_item=v_aa, coord_bounds=hd_coord_bounds, c_gate=c_hqkn, gate_1d=hqkn_arr,
        enforce_vec_max_mag=4095,
    )
    LG.add_canonical_dyadic_scale_check(
        cir, tag="atn.ekr_can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_hd,
        slot_vmap_on_vec=sp_hd.vars("s"), ind0_on_vec=sp_hd.ind(k=0),
        abs_ex_on_vec=c_kr_abs.ex, abs_2d=np.abs(wit.attn_k_raw_hd.astype(np.int64)),
        e_b_1d=wit.attn_ekr_b, e_b_ex=c_ekrb.ex, e_min_b=40, e_max_b=88, min_canonical_mag=2048,
        v_alpha_item=v_aa, coord_bounds=hd_coord_bounds, c_gate=c_hqkn, gate_1d=hqkn_arr,
        enforce_vec_max_mag=4095,
    )

    # KV Producer weld at `tau_p[s]`: extract `K_all[s, tau_p]` & `V_all[s, tau_p]` (`hd_max` elements)!
    class _FlatTauHdSpace:
        def __init__(self, sp_a3):
            self.nv = sp_a3.nv
            self._sp = sp_a3
        def sel(self):
            return self._sp.sel()
        def vars(self, ax):
            return (self._sp.vars("d") + self._sp.vars("tau")) if ax == "k" else self._sp.vars("s")

    sp_kp_ext, [c_kp_ext, c_vp_ext] = LG.add_onehot_slice_extract(
        ctx, cir, name="atn.kvprod", n_items=m_at, n_slices=t_pad, slice_w=hd_max,
        sp_vec=_FlatTauHdSpace(sp_amac), c_vec_cols=[c_k_all, c_v_all], vec_arrays_3d=[k_all_3d, v_all_3d],
        sp_slot=sp_a, c_ridx=c_taup, ridx_1d=wit.attn_tau_p, v_alpha_item=v_aa, v_alpha_out=v_ahd,
    )
    # Weld `K_all[s, tau_p]` (at full 14-bit `ek_s`) to `k_post_hd[s]` (at `ek_rope_arr`) via exact dyadic rescaling!
    kp_ext_2d = np.array([k_all_3d[s, wit.attn_tau_p[s]] for s in range(m_at)], dtype=np.int64)
    c_kp_ext_hd = sp_hd.col("kp_ext", kp_ext_2d.reshape(-1), phase=1)
    sp_hd.zero(c_kp_ext_hd.ex - Z.Ex.atom(Z.View(c_kp_ext.vec, varmap=sp_hd.vars("k") + sp_hd.vars("s"))), tag="atn.kpext_eq")
    LG.add_dyadic_pair_eq(
        cir, tag="atn.kprod_eq", sp_slot=sp_a, sp_row=sp_hd,
        e_a_1d=ek_rope_arr, e_b_1d=ek_s_arr, e_a_ex=ek_rope_ex, e_b_ex=c_eks.ex,
        c_a=c_kp, a_2d=wit.attn_k_post_hd, c_b=c_kp_ext_hd, b_2d=kp_ext_2d,
        tol_a=48, tol_b=48,
    )
    # Extract `u_q`-slice of `V_all[s, tau_p]` and bind to `v_prod_sl` (`W_v @ x_p`)!
    vp_ext_3d = np.array([v_all_3d[s, wit.attn_tau_p[s]] for s in range(m_at)]).reshape(m_at, n_hd_max_sl, t_o)
    class _AsKVSpace:
        def __init__(self, sp_o):
            self.nv = sp_o.nv
            self._sp = sp_o
        def sel(self):
            return self._sp.sel()
        def vars(self, ax):
            return self._sp.vars("o") if ax == "k" else self._sp.vars("s")

    sp_vpsl, [c_vpsl] = LG.add_onehot_slice_extract(
        ctx, cir, name="atn.vpsl", n_items=m_at, n_slices=n_hd_max_sl, slice_w=t_o,
        sp_vec=_AsKVSpace(sp_kp_ext), c_vec_cols=[c_vp_ext], vec_arrays_3d=[vp_ext_3d],
        sp_slot=sp_a, c_ridx=c_uq, ridx_1d=wit.attn_u_q, v_alpha_item=v_aa, v_alpha_out=v_arow,
    )
    vp_obs_on_sl = sp_vpsl.col("vp_obs", wit.attn_v_prod_sl.reshape(-1), phase=1)
    sp_vpsl.zero(vp_obs_on_sl.ex - Z.Ex.atom(Z.View(c_vp_obs.vec, varmap=sp_vpsl.vars("o") + sp_vpsl.vars("s"))), tag="atn.vpobs_eq")
    ew_v_b = np.array([o["ew_biased"] for o in wit.attn_wv_open], dtype=np.int64)
    ewv_cen_b = ew_v_b + exv_b - FMC.SCALE_EXP_BIAS - 10
    ewv_cen_ex = _view_p2_hdr(w_regs["wv"][1][5], w_regs["wv"][0], w_hdr_r, s_a_vars) + exv_ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10)
    eb_ex_v, c_hb_v, hb_arr_v, eb_arr_v, bias_arr_v = bias_hb["wv"]
    c_bias_v = _bind_bias_row_to_leaf(
        cir, tag="atn.wv", sp_slot=sp_a, s_slot_vars=s_a_vars, sp_row=sp_vpsl, t_o=t_o,
        bias_2d=bias_arr_v, sp_p2=w_regs["wv"][0], c_p2_msg=w_regs["wv"][1], salt_blk_r=salt_blk_r, c_hb=c_hb_v,
    )
    vb_2d = np.asarray(wit.attn_v_prod_sl, dtype=np.int64)
    # MLA `u_q >= v_head_dim / t_o`: zero V padding of the (decompressed) head -> the V slice must vanish
    c_ivp, ivp_arr = mla["ivp"]
    vb_2d = (1 - ivp_arr)[:, None] * vb_2d
    c_vb = sp_vpsl.col("vp_obs_eff", vb_2d.reshape(-1), phase=1)
    sp_vpsl.zero(c_vb.ex - (Z.Ex.const(1) - _slot_view_on_row(c_ivp, sp_vpsl, sp_a.nv)) * vp_obs_on_sl.ex,
                 tag="atn.vpobs_vpad")
    _add_dyadic_pair_bias_eq(
        cir, tag="atn.vprod_wv", sp_slot=sp_a, sp_row=sp_vpsl,
        e_a_1d=ev_s_arr, e_b_1d=ewv_cen_b, e_cw_1d=eb_arr_v, hb_1d=hb_arr_v,
        e_a_ex=c_evs.ex, e_b_ex=ewv_cen_ex, e_cw_ex=eb_ex_v, c_hb=c_hb_v,
        c_a=c_vpsl, a_2d=np.array([vp_ext_3d[s, wit.attn_u_q[s]] for s in range(m_at)]),
        c_b=c_vb, b_2d=vb_2d, c_c=c_bias_v, c_2d=bias_arr_v,
        tol_a=96, tol_b=512,
    )

    # 7. Full-Prefix `[0 .. t_a]` Causal Softmax + Native `softmax_lse` + `o_attn` Verification!
    sp_key = ctx.space("atn.key", [("s", s_kv_s), ("tau", tau_bits)], padded=False, content=m_at * t_pad)
    key_s = sp_key.vars("s")
    key_s_on_a = key_s + s_kv_pad
    tau_grid = np.broadcast_to(np.arange(t_pad, dtype=np.int64)[None, :], (m_at, t_pad))
    c_tau_act = LG.add_prefix_zero_pad_check(
        cir, sp_key, tag="atn.tau_pad",
        coord_ex=Z.Ex.atom(Z.IndexP(sp_key.vars("tau"), 1)),
        coord_vals_1d=tau_grid.reshape(-1),
        bound_ex_on_vec=Z.Ex.atom(Z.View(c_nexec.vec, varmap=key_s_on_a)),
        bound_vals_1d=np.repeat(nexec_a, t_pad),
        max_bits=max(env.tok_bits, tau_bits + 1),
        zero_cols=[],
    )
    sp_amac.zero(
        (Z.Ex.const(1) - Z.Ex.atom(Z.View(c_tau_act.vec, varmap=am_tau + am_s))) * c_k_all.ex,
        tag="atn.kall_tpad",
    )
    sp_amac.zero(
        (Z.Ex.const(1) - Z.Ex.atom(Z.View(c_tau_act.vec, varmap=am_tau + am_s))) * c_v_all.ex,
        tag="atn.vall_tpad",
    )
    # Private causal sliding window `win` from `norm_leaf[2 * l_a]` word `7` (`0` = full causal -> `w_eff = t_pad`)!
    c_wcode = sp_a.col("win_code", win_1d, phase=1)
    sp_a.zero(_view_p2_hdr(c_nrm_msg[FMC.NORM_WIN_LANE], sp_nrm, nrm_hdr_r, s_a_vars) - c_wcode.ex, tag="atn.nrm_win")
    c_wnz, wnz_arr = _add_is_nonzero(sp_a, "atn.win", c_wcode.ex, win_1d)
    weff_1d = np.where(wnz_arr == 1, win_1d, t_pad).astype(np.int64)
    c_wineff = sp_a.col("w_eff", weff_1d, phase=1)
    sp_a.zero(c_wineff.ex - (c_wcode.ex + (Z.Ex.const(1) - c_wnz.ex) * Z.Ex.const(t_pad)), tag="atn.wineff_eq")
    weff_m1 = weff_1d - 1
    c_weff_m1 = sp_a.col("w_eff_m1", weff_m1, phase=1)
    sp_a.zero(c_weff_m1.ex - (c_wineff.ex - Z.Ex.const(1)), tag="atn.weff_m1_eq")
    LG.range_check(cir, sp_a, "atn.weff_m1", c_weff_m1, weff_m1, LG.N_LIMBS_U21)

    caus_2d = (tau_grid <= wit.attn_t[:, None]).astype(np.uint8)
    dist_2d = (wit.attn_t[:, None] - tau_grid).astype(np.int64)
    inw_2d = (dist_2d < weff_1d[:, None]).astype(np.uint8)
    wsl_2d = np.where(inw_2d == 1, weff_1d[:, None] - 1 - dist_2d, dist_2d - weff_1d[:, None]).astype(np.int64)
    mask_2d = (caus_2d * inw_2d).astype(np.uint8)
    caus_sl = np.where(caus_2d == 1, wit.attn_t[:, None] - tau_grid, tau_grid - 1 - wit.attn_t[:, None]).astype(np.int64)

    dot_qk_2d = np.einsum("sd,std->st", wit.attn_q_post_hd, k_all_3d).astype(np.int64)
    # `dot_qk * inv_sqrt_dh_q14` vs `2^{(e_q + e_k) + 6} * score_q8`!
    sh_sc_1d = (eq_s_arr - FMC.SCALE_EXP_BIAS) + (ek_s_arr - FMC.SCALE_EXP_BIAS) + 6
    # Handle any negative `sh_sc` cleanly via pair shift `sh_pos = max(0, sh_sc)`, `sh_neg = max(0, -sh_sc)`
    sh_pos_1d = np.maximum(0, sh_sc_1d)
    sh_neg_1d = np.maximum(0, -sh_sc_1d)
    c_shp = sp_a.col("sh_pos", sh_pos_1d, phase=1)
    c_shn = sp_a.col("sh_neg", sh_neg_1d, phase=1)
    sp_a.zero(
        (c_shp.ex - c_shn.ex) - ((c_eqs.ex - Z.Ex.const(FMC.SCALE_EXP_BIAS)) + (c_eks.ex - Z.Ex.const(FMC.SCALE_EXP_BIAS)) + Z.Ex.const(6)),
        tag="atn.sh_sc_eq",
    )
    sp_a.zero(c_shp.ex * c_shn.ex, tag="atn.sh_sc_orth")
    pw_p_1d, c_pwp = LG.add_pow2_u5_col(sp_a, "atn.pwp", sh_pos_1d, c_shp.ex)
    pw_n_1d, c_pwn = LG.add_pow2_u5_col(sp_a, "atn.pwn", sh_neg_1d, c_shn.ex)

    sc_num2_2d = 2 * dot_qk_2d * g.inv_sqrt_dh_q14 * pw_n_1d[:, None] + pw_p_1d[:, None]
    den2_2d = 2 * pw_p_1d[:, None]
    score_2d = np.where(mask_2d == 1, sc_num2_2d // den2_2d, 0).astype(np.int64)
    sc_rem_2d = np.where(mask_2d == 1, sc_num2_2d - den2_2d * score_2d, 0).astype(np.int64)
    sc_rem_sl = np.where(mask_2d == 1, (den2_2d - 1) - sc_rem_2d, 0).astype(np.int64)
    SC_BIAS = 1 << 24
    score_b_2d = np.where(mask_2d == 1, score_2d + SC_BIAS, 0).astype(np.int64)

    mq_1d = np.zeros(m_at, dtype=np.int64)
    is_max_2d = np.zeros((m_at, t_pad), dtype=np.uint8)
    for s in range(m_at):
        valid_scores = np.where(mask_2d[s] == 1, score_2d[s], np.iinfo(np.int64).min)
        bj = int(np.argmax(valid_scores))
        mq_1d[s] = int(score_2d[s, bj])
        is_max_2d[s, bj] = 1

    dx_raw_2d = np.where(mask_2d == 1, mq_1d[:, None] - score_2d, 0).astype(np.int64)
    dx_hi_2d = np.where(mask_2d == 1, (dx_raw_2d >= (LG.EXP14_LEN - 1)).astype(np.uint8), 0).astype(np.uint8)
    dx_cl_2d = np.where(mask_2d == 1, np.minimum(dx_raw_2d, LG.EXP14_LEN - 1), 0).astype(np.int64)
    mlo_2d = (mask_2d * (1 - dx_hi_2d)).astype(np.uint8)
    mhi_2d = (mask_2d * dx_hi_2d).astype(np.uint8)
    dx_cap_2d = np.where(mlo_2d == 1, (LG.EXP14_LEN - 1) - dx_cl_2d, 0).astype(np.int64)
    dx_ov_2d = np.where(mhi_2d == 1, dx_raw_2d - (LG.EXP14_LEN - 1), 0).astype(np.int64)
    w_exp_2d = np.array([[LG.exp14_eval(int(dx_cl_2d[s, t])) for t in range(t_pad)] for s in range(m_at)], dtype=np.int64)
    w_eff_2d = (mask_2d.astype(np.int64) * w_exp_2d).astype(np.int64)
    z_num_1d = np.sum(w_eff_2d, axis=1).astype(np.int64)

    c_mq = sp_a.col("mq", mq_1d, phase=1)
    c_znum = sp_a.col("znum", z_num_1d, phase=1)

    c_mask = sp_key.col("mask", mask_2d.reshape(-1), phase=1)
    c_caus = sp_key.col("caus", caus_2d.reshape(-1), phase=1)
    c_inw = sp_key.col("inw", inw_2d.reshape(-1), phase=1)
    c_wsl = sp_key.col("wsl", wsl_2d.reshape(-1), phase=1)
    c_csl = sp_key.col("csl", caus_sl.reshape(-1), phase=1)
    c_dqk = sp_key.col("dqk", dot_qk_2d.reshape(-1), phase=1)
    c_sc = sp_key.col("sc", score_2d.reshape(-1), phase=1)
    c_scb = sp_key.col("scb", score_b_2d.reshape(-1), phase=1)
    c_srem = sp_key.col("srem", sc_rem_2d.reshape(-1), phase=1)
    c_srsl = sp_key.col("srsl", sc_rem_sl.reshape(-1), phase=1)
    c_imax = sp_key.col("imax", is_max_2d.reshape(-1), phase=1)
    c_dxr = sp_key.col("dxr", dx_raw_2d.reshape(-1), phase=1)
    c_dxh = sp_key.col("dxh", dx_hi_2d.reshape(-1), phase=1)
    c_mlo = sp_key.col("mlo", mlo_2d.reshape(-1), phase=1)
    c_mhi = sp_key.col("mhi", mhi_2d.reshape(-1), phase=1)
    c_dx = sp_key.col("dx", dx_cl_2d.reshape(-1), phase=1)
    c_dxc = sp_key.col("dxc", dx_cap_2d.reshape(-1), phase=1)
    c_dxo = sp_key.col("dxo", dx_ov_2d.reshape(-1), phase=1)
    c_wexp = sp_key.col("wexp", w_exp_2d.reshape(-1), phase=1)
    c_weff = sp_key.col("weff", w_eff_2d.reshape(-1), phase=1)

    tau_idx_ex = Z.Ex.atom(Z.IndexP(sp_key.vars("tau"), 1))
    ta_on_k = Z.Ex.atom(Z.View(c_ta.vec, varmap=key_s_on_a))
    isqrt_on_k = Z.Ex.atom(Z.View(c_isqrt.vec, varmap=key_s_on_a))
    pwp_on_k = Z.Ex.atom(Z.View(c_pwp.vec, varmap=key_s_on_a))
    pwn_on_k = Z.Ex.atom(Z.View(c_pwn.vec, varmap=key_s_on_a))
    mq_on_k = Z.Ex.atom(Z.View(c_mq.vec, varmap=key_s_on_a))

    # Fold `dot_qk[s, tau] = sum_d q_post[s, d] * K_all[s, tau, d]`
    cir.sumzero(
        sp_amac.nv,
        sp_amac.sel() * Z.Ex.atom(Z.View(v_atau, varmap=am_tau + am_s)) * (
            Z.Ex.atom(Z.View(c_qp.vec, varmap=am_d + am_s_on_a)) * c_k_all.ex
            - sp_amac.ind(d=0) * Z.Ex.atom(Z.View(c_dqk.vec, varmap=am_tau + am_s))
        ),
        eq_vars=(), tag="atn.dqk_fold",
    )

    sp_key.zero(c_mask.ex * (c_mask.ex - Z.Ex.const(1)), tag="atn.mask_bool")
    sp_key.zero(c_caus.ex * (c_caus.ex - Z.Ex.const(1)), tag="atn.caus_bool")
    sp_key.zero(
        c_csl.ex - (c_caus.ex * (ta_on_k - tau_idx_ex) + (Z.Ex.const(1) - c_caus.ex) * (tau_idx_ex - Z.Ex.const(1) - ta_on_k)),
        tag="atn.causal_bidir",
    )
    # Sliding window: `is_in_win == 1` <=> `t_a - tau <= w_eff - 1` (bidirectional range-checked slack; non-causal
    # `tau > t_a` forces `is_in_win == 1`), and the effective key mask is `is_causal * is_in_win`!
    weff_on_k = Z.Ex.atom(Z.View(c_wineff.vec, varmap=key_s_on_a))
    dist_ex = ta_on_k - tau_idx_ex
    sp_key.zero(c_inw.ex * (c_inw.ex - Z.Ex.const(1)), tag="atn.inw_bool")
    sp_key.zero(
        c_wsl.ex - (c_inw.ex * (weff_on_k - Z.Ex.const(1) - dist_ex) + (Z.Ex.const(1) - c_inw.ex) * (dist_ex - weff_on_k)),
        tag="atn.win_bidir",
    )
    LG.range_check(cir, sp_key, "atn.wsl", c_wsl, wsl_2d.reshape(-1), LG.N_LIMBS_U28)
    sp_key.zero(c_mask.ex - c_caus.ex * c_inw.ex, tag="atn.mask_win")
    LG.range_check(cir, sp_key, "atn.csl", c_csl, caus_sl.reshape(-1), LG.N_LIMBS_U21)

    c_dqk_is = sp_key.col("dqk_is", (dot_qk_2d * g.inv_sqrt_dh_q14).reshape(-1), phase=1)
    sp_key.zero(c_dqk_is.ex - c_dqk.ex * isqrt_on_k, tag="atn.dqk_is_eq")
    den2_on_k = Z.Ex.const(2) * pwp_on_k
    sp_key.zero(
        c_mask.ex * ((Z.Ex.const(2) * c_dqk_is.ex * pwn_on_k + pwp_on_k) - (den2_on_k * c_sc.ex + c_srem.ex)),
        tag="atn.sc_div",
    )
    sp_key.zero(c_mask.ex * (c_srsl.ex - (den2_on_k - Z.Ex.const(1) - c_srem.ex)), tag="atn.srem_lt")
    sp_key.zero((Z.Ex.const(1) - c_mask.ex) * c_sc.ex, tag="atn.sc_zoff")
    sp_key.zero((Z.Ex.const(1) - c_mask.ex) * c_srem.ex, tag="atn.srem_zoff")
    sp_key.zero((Z.Ex.const(1) - c_mask.ex) * c_srsl.ex, tag="atn.srsl_zoff")
    sp_key.zero(c_scb.ex - c_mask.ex * (c_sc.ex + Z.Ex.const(SC_BIAS)), tag="atn.sc_bias")
    LG.range_check_exact_bits(cir, sp_key, "atn.scb", c_scb, score_b_2d.reshape(-1), 26)
    LG.range_check(cir, sp_key, "atn.srem", c_srem, sc_rem_2d.reshape(-1), LG.N_LIMBS_U35)
    LG.range_check(cir, sp_key, "atn.srsl", c_srsl, sc_rem_sl.reshape(-1), LG.N_LIMBS_U35)

    sp_key.zero(c_imax.ex * (c_imax.ex - Z.Ex.const(1)), tag="atn.imax_bool")
    sp_key.zero(c_imax.ex * (Z.Ex.const(1) - c_mask.ex), tag="atn.imax_masked")
    sp_key.zero(c_mask.ex * (c_dxr.ex - (mq_on_k - c_sc.ex)), tag="atn.dxr_eq")
    sp_key.zero((Z.Ex.const(1) - c_mask.ex) * c_dxr.ex, tag="atn.dxr_zoff")
    sp_key.zero(c_imax.ex * c_dxr.ex, tag="atn.imax_dx0")
    LG.range_check(cir, sp_key, "atn.dxr", c_dxr, dx_raw_2d.reshape(-1), LG.N_LIMBS_U28)

    sp_key.zero(c_dxh.ex * (c_dxh.ex - Z.Ex.const(1)), tag="atn.dxh_bool")
    sp_key.zero((Z.Ex.const(1) - c_mask.ex) * c_dxh.ex, tag="atn.dxh_zoff")
    sp_key.zero(c_mlo.ex - c_mask.ex * (Z.Ex.const(1) - c_dxh.ex), tag="atn.mlo_eq")
    sp_key.zero(c_mhi.ex - c_mask.ex * c_dxh.ex, tag="atn.mhi_eq")
    sp_key.zero(c_mlo.ex * (c_dx.ex - c_dxr.ex), tag="atn.dx_lo")
    sp_key.zero(c_mhi.ex * (c_dx.ex - Z.Ex.const(LG.EXP14_LEN - 1)), tag="atn.dx_hi")
    sp_key.zero((Z.Ex.const(1) - c_mask.ex) * c_dx.ex, tag="atn.dx_zoff")
    sp_key.zero(c_mlo.ex * (c_dxc.ex - (Z.Ex.const(LG.EXP14_LEN - 1) - c_dx.ex)), tag="atn.dxc_eq")
    sp_key.zero((Z.Ex.const(1) - c_mlo.ex) * c_dxc.ex, tag="atn.dxc_zoff")
    sp_key.zero(c_mhi.ex * (c_dxo.ex - (c_dxr.ex - Z.Ex.const(LG.EXP14_LEN - 1))), tag="atn.dxo_eq")
    sp_key.zero((Z.Ex.const(1) - c_mhi.ex) * c_dxo.ex, tag="atn.dxo_zoff")
    LG.range_check(cir, sp_key, "atn.dxc", c_dxc, dx_cap_2d.reshape(-1), LG.N_LIMBS_U14)
    LG.range_check(cir, sp_key, "atn.dxo", c_dxo, dx_ov_2d.reshape(-1), LG.N_LIMBS_U28)

    cir.lookup("exp14", sp_key.nv, [c_dx.ex, c_wexp.ex, Z.Ex.const(1)], sel=sp_key.sel(),
               vals=[dx_cl_2d.reshape(-1), w_exp_2d.reshape(-1), np.ones(sp_key.content, dtype=np.int64)],
               sel_vals=np.ones(sp_key.content, dtype=np.int64))
    sp_key.zero(c_weff.ex - c_mask.ex * c_wexp.ex, tag="atn.weff_eq")

    aa_on_k = Z.Ex.atom(Z.View(v_aa, varmap=key_s_on_a))
    cir.sumzero(sp_key.nv, sp_key.sel() * aa_on_k * (c_imax.ex - sp_key.ind(tau=0)), eq_vars=(), tag="atn.imax_sum1")
    cir.sumzero(
        sp_key.nv,
        sp_key.sel() * aa_on_k * (c_weff.ex - sp_key.ind(tau=0) * Z.Ex.atom(Z.View(c_znum.vec, varmap=key_s_on_a))),
        eq_vars=(), tag="atn.znum_sum",
    )

    # 6. Pre-Challenge `Q_LSE(t_a, l_a, q_hd)` & `K_RAW(tau_p, l_a, kv_hd)` Openings!
    #    Authenticates ALL `head_dim_max` coordinates of BOTH `q_raw_hd` (`c_qr`, `c_eqrb`) and
    #    `k_raw_hd` (`c_kr`, `c_ekrb`) PLUS `lse_q8` (`c_lseh_s`) against `Public(trace_root)` BEFORE `u_q` is drawn!
    qlse_msgs = FTC.encode_qlse_leaf_words_batch(
        env,
        np.array([o["leaf_idx"] for o in wit.attn_qlse_open], dtype=np.int64),
        np.array([o["t"] for o in wit.attn_qlse_open], dtype=np.int64),
        np.array([o["l"] for o in wit.attn_qlse_open], dtype=np.int64),
        np.array([o["q_hd"] for o in wit.attn_qlse_open], dtype=np.int64),
        np.stack([o["q_raw_hd"] for o in wit.attn_qlse_open]).astype(np.int16),
        np.array([o["eqr_b"] for o in wit.attn_qlse_open], dtype=np.int64),
        np.array([o["lse_q8"] for o in wit.attn_qlse_open], dtype=np.int64),
        np.stack([o["salt"] for o in wit.attn_qlse_open]),
    ).reshape(m_at, env.n_qlse_blocks, 8)
    kraw_msgs = FTC.encode_kraw_leaf_words_batch(
        env,
        np.array([o["leaf_idx"] for o in wit.attn_kraw_open], dtype=np.int64),
        np.array([o["t"] for o in wit.attn_kraw_open], dtype=np.int64),
        np.array([o["l"] for o in wit.attn_kraw_open], dtype=np.int64),
        np.array([o["kv_hd"] for o in wit.attn_kraw_open], dtype=np.int64),
        np.stack([o["k_raw_hd"] for o in wit.attn_kraw_open]).astype(np.int16),
        np.array([o["ekr_b"] for o in wit.attn_kraw_open], dtype=np.int64),
        np.stack([o["salt"] for o in wit.attn_kraw_open]),
    ).reshape(m_at, env.n_kraw_blocks, 8)

    sp_p2lse, _, c_lse_msg, _, c_lse_iacc, lse_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2lse", n_items=m_at, n_sponge_blocks=env.n_qlse_blocks, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_trace_root, msg_words_3d=qlse_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.attn_qlse_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.attn_qlse_open]),
        domain_sponge=FTC.DOM_TR_LSE, fixed_top_bits=(1, 1, 0), min_s_bits=s_bits, B=p2_B,
    )
    sp_p2kr, _, c_kr_msg, _, c_kr_iacc, kr_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "atn.p2kr", n_items=m_at, n_sponge_blocks=env.n_kraw_blocks, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_trace_root, msg_words_3d=kraw_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.attn_kraw_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.attn_kraw_open]),
        domain_sponge=FTC.DOM_TR_KRAW, fixed_top_bits=(1, 0, 1), min_s_bits=s_bits, B=p2_B,
    )
    n_hd_blk = env.n_hd_words // 8
    lse_hdr_r = n_hd_blk
    c_ql_tl = sp_a.col("ql_tl", wit.attn_t * g.n_layers + wit.attn_l, phase=1)
    c_kr_tl = sp_a.col("kr_tl", wit.attn_tau_p * g.n_layers + wit.attn_l, phase=1)
    sp_a.zero(c_ql_tl.ex - (c_ta.ex * c_nl.ex + c_la.ex), tag="atn.ql_tl_eq")
    sp_a.zero(c_kr_tl.ex - (c_taup.ex * c_nl.ex + c_la.ex), tag="atn.kr_tl_eq")
    exp_lse_idx = Z.Ex.const((3 * quarter) % P) + c_ql_tl.ex * c_nq.ex + c_qhd.ex
    exp_kr_idx = Z.Ex.const((2 * quarter + (quarter // 2)) % P) + c_kr_tl.ex * c_nkv.ex + c_kvhd.ex

    sp_a.zero(_view_p2_hdr(c_lse_iacc, sp_p2lse, lse_ml, s_a_vars) - exp_lse_idx, tag="atn.lse_iacc")
    sp_a.zero(_view_p2_hdr(c_lse_msg[0], sp_p2lse, lse_hdr_r, s_a_vars) - exp_lse_idx, tag="atn.lse_h0")
    sp_a.zero(_view_p2_hdr(c_lse_msg[1], sp_p2lse, lse_hdr_r, s_a_vars) - c_ta.ex, tag="atn.lse_t")
    sp_a.zero(_view_p2_hdr(c_lse_msg[2], sp_p2lse, lse_hdr_r, s_a_vars) - c_la.ex, tag="atn.lse_l")
    sp_a.zero(_view_p2_hdr(c_lse_msg[3], sp_p2lse, lse_hdr_r, s_a_vars) - c_qhd.ex, tag="atn.lse_qh")
    sp_a.zero(_view_p2_hdr(c_lse_msg[4], sp_p2lse, lse_hdr_r, s_a_vars) - c_eqrb.ex, tag="atn.lse_eqrb")

    sp_a.zero(_view_p2_hdr(c_kr_iacc, sp_p2kr, kr_ml, s_a_vars) - exp_kr_idx, tag="atn.kr_iacc")
    sp_a.zero(_view_p2_hdr(c_kr_msg[0], sp_p2kr, lse_hdr_r, s_a_vars) - exp_kr_idx, tag="atn.kr_h0")
    sp_a.zero(_view_p2_hdr(c_kr_msg[1], sp_p2kr, lse_hdr_r, s_a_vars) - c_taup.ex, tag="atn.kr_tp")
    sp_a.zero(_view_p2_hdr(c_kr_msg[2], sp_p2kr, lse_hdr_r, s_a_vars) - c_la.ex, tag="atn.kr_l")
    sp_a.zero(_view_p2_hdr(c_kr_msg[3], sp_p2kr, lse_hdr_r, s_a_vars) - c_kvhd.ex, tag="atn.kr_kvh")
    sp_a.zero(_view_p2_hdr(c_kr_msg[4], sp_p2kr, lse_hdr_r, s_a_vars) - c_ekrb.ex, tag="atn.kr_ekrb")

    lse_hd_1d = np.array([int(o["lse_q8"]) for o in wit.attn_qlse_open], dtype=np.int64)
    c_lseh_s = sp_a.col("lseh", lse_hd_1d, phase=1)
    sp_a.zero(
        _view_p2_hdr(c_lse_msg[5], sp_p2lse, lse_hdr_r, s_a_vars) - (c_lseh_s.ex + Z.Ex.const(FTC.LSE_Q8_BIAS)),
        tag="atn.lseh_eq",
    )

    if env.n_hd_pad == hd_max:
        sp_qk_bind = sp_hd
        c_qr_bind, c_kr_bind = c_qr, c_kr
    else:
        hdp_bits = (env.n_hd_pad - 1).bit_length()
        sp_qk_bind = ctx.space("atn.hdp", [("s", s_bits), ("k", hdp_bits)], padded=False, content=m_at * env.n_hd_pad)
        qr_p2d = np.zeros((m_at, env.n_hd_pad), dtype=np.int64)
        kr_p2d = np.zeros((m_at, env.n_hd_pad), dtype=np.int64)
        qr_p2d[:, :hd_max] = wit.attn_q_raw_hd
        kr_p2d[:, :hd_max] = wit.attn_k_raw_hd
        c_qr_bind, _, _ = LG.add_signed_i14_col(cir, sp_qk_bind, "qraw_p", qr_p2d.reshape(-1))
        c_kr_bind, _, _ = LG.add_signed_i14_col(cir, sp_qk_bind, "kraw_p", kr_p2d.reshape(-1))
        pad_diff = hdp_bits - hd_bits
        vmap_hd0 = sp_hd.vars("k") + [("const", 0)] * pad_diff + sp_hd.vars("s")
        sp_hd.zero(c_qr.ex - Z.Ex.atom(Z.View(c_qr_bind.vec, varmap=vmap_hd0)), tag="atn.qr_p_eq")
        sp_hd.zero(c_kr.ex - Z.Ex.atom(Z.View(c_kr_bind.vec, varmap=vmap_hd0)), tag="atn.kr_p_eq")
        sp_qk_bind.zero((sp_qk_bind.sel() - sp_qk_bind.lt("k", hd_max)) * c_qr_bind.ex, tag="atn.qr_p_z")
        sp_qk_bind.zero((sp_qk_bind.sel() - sp_qk_bind.lt("k", hd_max)) * c_kr_bind.ex, tag="atn.kr_p_z")

    p10_fillers.append(LG.bind_packed_i15_to_sponge(
        cir, tag="atn.rlc_qraw", n_items=m_at, sp_vec=sp_qk_bind, c_val=c_qr_bind,
        sp_p2=sp_p2lse, c_p2_msg=c_lse_msg, r_blk_offset=0, n_blk=n_hd_blk,
        v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=qlse_msgs[:, :n_hd_blk, :],
    ))
    p10_fillers.append(LG.bind_packed_i15_to_sponge(
        cir, tag="atn.rlc_kraw", n_items=m_at, sp_vec=sp_qk_bind, c_val=c_kr_bind,
        sp_p2=sp_p2kr, c_p2_msg=c_kr_msg, r_blk_offset=0, n_blk=n_hd_blk,
        v_alpha_item=v_aa, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=kraw_msgs[:, :n_hd_blk, :],
    ))

    # Account for BF16 Tensor-Core rounding jitter `lse_hd - m_q` possibly `-1..-64` (`<= 0.25` logit) when 1 key dominates (`lse ≈ m_q`)!
    # Strict 6-bit range `[0, 64)` on `dlse_nsl == 64 + lse_hd - m_q` enforces `-64 <= lse_hd - m_q <= -1` (`lse_hd < m_q` strictly) on `dl_neg == 1`!
    # FlashAttention with `s_aux = sinks` returns `lse_tot = log(sum exp(s) + exp(sink))`, so the committed
    # `lse_q8` is `lse_tot` on sink layers.  The keys-only `lse_keys` is then a separate private column pinned by the
    # partition check below (`Z_num * exp14(lse_keys - m_q) ~= 2^28`), with `lse_keys == lse_q8` EXACTLY on sink-free
    # layers and `|lse_keys + delta8(sink) - lse_q8| <= LSE_SINK_TOL` on sink layers.
    mc_u = wit.unified["mc"]
    hs_1d = np.array([int(mc_u.layer_meta[int(l)]["has_sink"]) for l in wit.attn_l], dtype=np.int64)
    e14 = np.asarray(LG.EXP14_TABLE[:LG.EXP14_LEN], dtype=np.int64)
    d_best = np.array([int(np.argmin(np.abs(int(z) * e14 - (1 << 28)))) for z in z_num_1d], dtype=np.int64)
    lsek_1d = np.where(hs_1d == 1, mq_1d + d_best, lse_hd_1d).astype(np.int64)
    c_lsek = sp_a.col("lse_keys", lsek_1d, phase=1)
    dlse_raw = lsek_1d - mq_1d
    dlse_neg = (dlse_raw < 0).astype(np.uint8)
    dlse_cl = np.where(dlse_neg == 1, 0, np.minimum(dlse_raw, LG.EXP14_LEN - 1)).astype(np.int64)
    dlse_nsl = np.where(dlse_neg == 1, 64 + dlse_raw, 0).astype(np.int64)
    dlse_cap = np.where(dlse_neg == 0, (LG.EXP14_LEN - 1) - dlse_cl, 0).astype(np.int64)
    else_1d = np.array([LG.exp14_eval(int(d)) for d in dlse_cl], dtype=np.int64)
    LSE_TARGET = 1 << 28
    LSE_TOL = 15 << 23  # Covers worst-case Qwen3 layer-0 QK-Norm outlier gamma (`eq=5, ek=3`) quantization while rejecting KV eviction!
    lse_prod_err = z_num_1d * else_1d - LSE_TARGET
    lse_psp = LSE_TOL + lse_prod_err
    lse_psm = LSE_TOL - lse_prod_err
    if not Z.FORCE and (
        int(lse_psp.min()) < 0 or int(lse_psm.min()) < 0
        or int(dlse_nsl.min()) < 0 or int(dlse_nsl.max()) >= 64
        or int(dlse_cap.min()) < 0
    ):
        raise Z.ProofError(
            f"atn.lse native softmax_lse mismatch: min psp={int(lse_psp.min())}, psm={int(lse_psm.min())}, "
            f"nsl=[{int(dlse_nsl.min())},{int(dlse_nsl.max())}], cap={int(dlse_cap.min())}"
        )

    c_dln = sp_a.col("dl_neg", dlse_neg, phase=1)
    c_dlcl = sp_a.col("dl_cl", dlse_cl, phase=1)
    c_dlnsl = sp_a.col("dl_nsl", dlse_nsl, phase=1)
    c_dlcap = sp_a.col("dl_cap", dlse_cap, phase=1)
    c_else = sp_a.col("else14", else_1d, phase=1)
    c_lpsp = sp_a.col("lse_psp", lse_psp, phase=1)
    c_lpsm = sp_a.col("lse_psm", lse_psm, phase=1)
    sp_a.zero(c_dln.ex * (c_dln.ex - Z.Ex.const(1)), tag="atn.dln_bool")
    sp_a.zero(c_dln.ex * c_dlcl.ex, tag="atn.dlcl_neg0")
    sp_a.zero((Z.Ex.const(1) - c_dln.ex) * (c_dlcl.ex - (c_lsek.ex - c_mq.ex)), tag="atn.dlcl_pos")
    sp_a.zero(c_dln.ex * (c_dlnsl.ex - (Z.Ex.const(64) + c_lsek.ex - c_mq.ex)), tag="atn.dlnsl_eq")
    sp_a.zero((Z.Ex.const(1) - c_dln.ex) * c_dlnsl.ex, tag="atn.dlnsl_zoff")
    sp_a.zero((Z.Ex.const(1) - c_dln.ex) * (c_dlcap.ex - (Z.Ex.const(LG.EXP14_LEN - 1) - c_dlcl.ex)), tag="atn.dlcap_eq")
    sp_a.zero(c_dln.ex * c_dlcap.ex, tag="atn.dlcap_zoff")
    LG.range_check(cir, sp_a, "atn.dlcl", c_dlcl, dlse_cl, LG.N_LIMBS_U14)
    LG.range_check_exact_bits(cir, sp_a, "atn.dlnsl", c_dlnsl, dlse_nsl, 6)
    LG.range_check(cir, sp_a, "atn.dlcap", c_dlcap, dlse_cap, LG.N_LIMBS_U14)
    cir.lookup("exp14", sp_a.nv, [c_dlcl.ex, c_else.ex, Z.Ex.const(1)], sel=sp_a.sel(),
               vals=[dlse_cl, else_1d, np.ones(m_at, dtype=np.int64)], sel_vals=np.ones(m_at, dtype=np.int64))
    sp_a.zero(c_lpsp.ex - (Z.Ex.const(LSE_TOL) + c_znum.ex * c_else.ex - Z.Ex.const(LSE_TARGET)), tag="atn.lse_prod_p")
    sp_a.zero(c_lpsm.ex - (Z.Ex.const(LSE_TOL) - c_znum.ex * c_else.ex + Z.Ex.const(LSE_TARGET)), tag="atn.lse_prod_m")
    LG.range_check(cir, sp_a, "atn.lpsp", c_lpsp, lse_psp, LG.N_LIMBS_U28)
    LG.range_check(cir, sp_a, "atn.lpsm", c_lpsm, lse_psm, LG.N_LIMBS_U28)

    c_r14, r14_1d, c_hs, _hs, c_lt, lt_1d = _compile_unified_sinks(
        ctx, cir, env=env, wit=wit, lf=lf, sp_a=sp_a, s_a_vars=s_a_vars, v_aa=v_aa, v_arow=v_arow, c_la=c_la,
        c_qhd=c_qhd, c_lsek=c_lsek, lsek_1d=lsek_1d, cfg_cols=cfg_cols, pub_model_id=pub_model_id,
        p10_fillers=p10_fillers, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane, p2_B=p2_B)
    # FA `s_aux` LSE weld: sink-free layers `lse_keys == lse_q8` exactly; sink layers `lse_tot ~= lse_q8`.
    sp_a.zero((Z.Ex.const(1) - c_hs.ex) * (c_lsek.ex - c_lseh_s.ex), tag="atn.lsek_nosink")
    dlt8 = lt_1d - lse_hd_1d
    bsp = _hs * (LSE_SINK_TOL + dlt8)
    bsm = _hs * (LSE_SINK_TOL - dlt8)
    if not Z.FORCE and (int(bsp.min()) < 0 or int(bsm.min()) < 0):
        raise Z.ProofError(f"atn.lse_sink: FlashAttention s_aux lse_tot mismatch (max |d|={int(np.abs(dlt8 * _hs).max())})")
    c_bsp = sp_a.col("lse_sink_sp", bsp, phase=1)
    c_bsm = sp_a.col("lse_sink_sm", bsm, phase=1)
    sp_a.zero(c_bsp.ex - c_hs.ex * (Z.Ex.const(LSE_SINK_TOL) + c_lt.ex - c_lseh_s.ex), tag="atn.lse_sink_p")
    sp_a.zero(c_bsm.ex - c_hs.ex * (Z.Ex.const(LSE_SINK_TOL) - c_lt.ex + c_lseh_s.ex), tag="atn.lse_sink_m")
    LG.range_check(cir, sp_a, "atn.lse_sink_sp", c_bsp, bsp, LG.N_LIMBS_U14)
    LG.range_check(cir, sp_a, "atn.lse_sink_sm", c_bsm, bsm, LG.N_LIMBS_U14)

    # Value weighted sum `wv_sum[s, d] = sum_tau w_eff[s, tau] * V_all[s, tau, d]` -> `o_attn[q_hd, u_q]`!
    wv_2d = np.einsum("st,std->sd", w_eff_2d, v_all_3d).astype(np.int64)
    c_wv = sp_hd.col("wv_sum", wv_2d.reshape(-1), phase=1)
    cir.sumzero(
        sp_amac.nv,
        sp_amac.sel() * Z.Ex.atom(Z.View(v_ahd, varmap=am_d + am_s_on_a)) * (
            Z.Ex.atom(Z.View(c_weff.vec, varmap=am_tau + am_s)) * c_v_all.ex
            - sp_amac.ind(tau=0) * Z.Ex.atom(Z.View(c_wv.vec, varmap=am_d + am_s_on_a))
        ),
        eq_vars=(), tag="atn.wv_fold",
    )
    wv_q_2d = np.rint(wv_2d.astype(np.float64) / z_num_1d[:, None].astype(np.float64)).astype(np.int64)
    wv_err = z_num_1d[:, None] * wv_q_2d - wv_2d
    wv_sp = 64 * z_num_1d[:, None] + wv_err
    wv_sm = 64 * z_num_1d[:, None] - wv_err
    c_wvq = sp_hd.col("wv_q", wv_q_2d.reshape(-1), phase=1)
    c_wvsp = sp_hd.col("wv_sp", wv_sp.reshape(-1), phase=1)
    c_wvsm = sp_hd.col("wv_sm", wv_sm.reshape(-1), phase=1)
    znum_hd = Z.Ex.atom(Z.View(c_znum.vec, varmap=sp_hd.vars("s")))
    sp_hd.zero(c_wvsp.ex - (Z.Ex.const(64) * znum_hd + znum_hd * c_wvq.ex - c_wv.ex), tag="atn.wv_div_p")
    sp_hd.zero(c_wvsm.ex - (Z.Ex.const(64) * znum_hd - znum_hd * c_wvq.ex + c_wv.ex), tag="atn.wv_div_m")
    LG.range_check(cir, sp_hd, "atn.wvsp", c_wvsp, wv_sp.reshape(-1), LG.N_LIMBS_U42)
    LG.range_check(cir, sp_hd, "atn.wvsm", c_wvsm, wv_sm.reshape(-1), LG.N_LIMBS_U42)

    wvq_3d = wv_q_2d.reshape(m_at, n_hd_max_sl, t_o)
    sp_wvsl, [c_wvsl] = LG.add_onehot_slice_extract(
        ctx, cir, name="atn.wvsl", n_items=m_at, n_slices=n_hd_max_sl, slice_w=t_o,
        sp_vec=sp_hd, c_vec_cols=[c_wvq], vec_arrays_3d=[wvq_3d],
        sp_slot=sp_a, c_ridx=c_uq, ridx_1d=wit.attn_u_q, v_alpha_item=v_aa, v_alpha_out=v_arow,
    )
    n_k_slices = kt // t_o
    oa_3d = oa_q_2d.reshape(m_at, n_k_slices, t_o)
    sp_oasl, [c_oasl] = LG.add_onehot_slice_extract(
        ctx, cir, name="atn.oasl", n_items=m_at, n_slices=n_k_slices, slice_w=t_o,
        sp_vec=sp_av, c_vec_cols=[c_oaq], vec_arrays_3d=[oa_3d],
        sp_slot=sp_a, c_ridx=c_qsl, ridx_1d=wit.attn_q_hd * n_hd_sl_val + wit.attn_u_q,
        v_alpha_item=v_aa, v_alpha_out=v_arow,
    )
    c_wv_on_oa = sp_oasl.col("wv_ref", np.array([wvq_3d[s, wit.attn_u_q[s]] for s in range(m_at)]).reshape(-1), phase=1)
    sp_oasl.zero(c_wv_on_oa.ex - Z.Ex.atom(Z.View(c_wvsl.vec, varmap=sp_oasl.vars("o") + sp_oasl.vars("s"))), tag="atn.wvoa_eq")
    eo_b_arr = np.array([o["eo_b"] for o in wit.attn_st_q_open], dtype=np.int64)
    eo_ex = _view_p2_hdr(c_stq_msg[5], sp_stq, st_hdr_r, s_a_vars)
    wv_ref_2d = np.array([wvq_3d[s, wit.attn_u_q[s]] for s in range(m_at)])
    # Attention sinks: `o = (sum_tau p_tau V_tau) * sigmoid(lse - sink)`, i.e. the key-normalised value sum
    # rescaled by the constrained `r14 / 2^14` (`r14 == 2^14` exactly for sink-free layers / families).
    from . import llm_v3_moe as MOE
    r14_row = Z.Ex.atom(Z.View(c_r14.vec, varmap=sp_oasl.vars("s")[:c_r14.vec.nbits]
                               + [("const", 0)] * max(0, c_r14.vec.nbits - len(sp_oasl.vars("s")))))
    num_v = (wv_ref_2d * r14_1d[:, None]).reshape(-1)
    c_wv_cmp, wv_cmp = MOE._floor_div(cir, sp_oasl, "atn.wv_sink", c_wv_on_oa.ex * r14_row, num_v,
                                      LG.EXP14_SCALE, 42, 1 << 40)
    wv_cmp_2d = np.asarray(wv_cmp, dtype=np.int64).reshape(m_at, t_o)
    LG.add_dyadic_pair_eq(
        cir, tag="atn.oa_eq_wv", sp_slot=sp_a, sp_row=sp_oasl,
        e_a_1d=eo_b_arr, e_b_1d=ev_s_arr, e_a_ex=eo_ex, e_b_ex=c_evs.ex,
        c_a=c_oasl, a_2d=np.array([oa_3d[s, wit.attn_q_hd[s] * n_hd_sl_val + wit.attn_u_q[s]] for s in range(m_at)]),
        c_b=c_wv_cmp, b_2d=wv_cmp_2d,
        tol_a=192, tol_b=192,
    )

    # 8. Attention Residual Weld: `h_mid_q[r_o] ≈ h_in_q[r_o] + yo_obs`!
    hinq_3d = hin_q_2d.reshape(m_at, n_k_slices, t_o)
    hmidq_3d = hmid_q_2d.reshape(m_at, n_k_slices, t_o)
    sp_arsl, [c_hi_sl, c_hm_sl] = LG.add_onehot_slice_extract(
        ctx, cir, name="atn.rsl", n_items=m_at, n_slices=n_k_slices, slice_w=t_o,
        sp_vec=sp_av, c_vec_cols=[c_hinq, c_hmidq], vec_arrays_3d=[hinq_3d, hmidq_3d],
        sp_slot=sp_a, c_ridx=c_ro, ridx_1d=wit.attn_r_o, v_alpha_item=v_aa, v_alpha_out=v_arow,
    )
    yo_on_rsl = sp_arsl.col("yo", wit.attn_yo_obs.reshape(-1), phase=1)
    sp_arsl.zero(yo_on_rsl.ex - Z.Ex.atom(Z.View(c_yo_obs.vec, varmap=sp_arsl.vars("o") + sp_arsl.vars("s"))), tag="atn.yo_rsl_eq")

    ehin_b_arr = np.array([o["ehin_b"] for o in wit.attn_st_q_open], dtype=np.int64)
    ehmid_b_arr = np.array([o["ehmid_b"] for o in wit.attn_st_q_open], dtype=np.int64)
    ew_o_b = np.array([o["ew_biased"] for o in wit.attn_wo_open], dtype=np.int64)
    eyo_b_arr = ew_o_b + eo_b_arr - FMC.SCALE_EXP_BIAS - 10
    ehin_ex = _view_p2_hdr(c_stq_msg[3], sp_stq, st_hdr_r, s_a_vars)
    ehmid_ex = _view_p2_hdr(c_stq_msg[4], sp_stq, st_hdr_r, s_a_vars)
    eyo_ex = _view_p2_hdr(w_regs["wo"][1][5], w_regs["wo"][0], w_hdr_r, s_a_vars) + eo_ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10)
    # Optional `o_proj` bias (gpt-oss): `y = W_o @ o + b_o`, bias welded 1-to-1 to the authenticated `W_o` tile words.
    sp_wo, cw_wo, _wm_o, _tl_o, eb_arr_o, bias_arr_o = w_regs["wo"]
    eb_ex_o = _view_p2_hdr(cw_wo[FMC.W_BIAS_EB_LANE], sp_wo, salt_blk_r, s_a_vars)
    c_hb_o, hb_arr_o = _add_is_nonzero(sp_a, "atn.wo_hb", eb_ex_o, eb_arr_o)
    c_bias_o = _bind_bias_row_to_leaf(
        cir, tag="atn.wo", sp_slot=sp_a, s_slot_vars=s_a_vars, sp_row=sp_arsl, t_o=t_o,
        bias_2d=bias_arr_o, sp_p2=sp_wo, c_p2_msg=cw_wo, salt_blk_r=salt_blk_r, c_hb=c_hb_o,
    )
    yob = np.array(wit.attn_yo_obs, dtype=np.int64, copy=True)
    for s_i in range(m_at):
        if hb_arr_o[s_i]:
            yob[s_i] += np.asarray(LG_dyadic_round(bias_arr_o[s_i], int(eb_arr_o[s_i]), int(eyo_b_arr[s_i])))
    c_yob = sp_arsl.col("yo_b", yob.reshape(-1), phase=1)
    _add_dyadic_pair_bias_eq(
        cir, tag="atn.yo_bias", sp_slot=sp_a, sp_row=sp_arsl,
        e_a_1d=eyo_b_arr, e_b_1d=eyo_b_arr, e_cw_1d=eb_arr_o, hb_1d=hb_arr_o,
        e_a_ex=eyo_ex, e_b_ex=eyo_ex, e_cw_ex=eb_ex_o, c_hb=c_hb_o,
        c_a=c_yob, a_2d=yob, c_b=yo_on_rsl, b_2d=wit.attn_yo_obs, c_c=c_bias_o, c_2d=bias_arr_o,
        tol_a=1, tol_b=1,
    )
    c_y_res, y_res_2d = c_yob, yob
    LG.add_dyadic_triple_residual(
        cir, tag="atn.res", sp_slot=sp_a, sp_row=sp_arsl,
        e_nxt_1d=ehmid_b_arr, e_cur_1d=ehin_b_arr, e_y_1d=eyo_b_arr,
        e_nxt_ex=ehmid_ex, e_cur_ex=ehin_ex, e_y_ex=eyo_ex,
        c_hnxt=c_hm_sl, hnxt_2d=np.array([hmidq_3d[s, wit.attn_r_o[s]] for s in range(m_at)]),
        c_hcur=c_hi_sl, hcur_2d=np.array([hinq_3d[s, wit.attn_r_o[s]] for s in range(m_at)]),
        c_y=c_y_res, y_2d=y_res_2d, tol_h=96, tol_y=32,
    )

    # Enforce zero padding outside `[0, d_model)` / `[0, d_q)` AND canonical dyadic exponents on BOTH
    # query `State(t_a, l_a)` (`ehin_q`, `ehmid_q`, `eo_q`) AND KV-producer `State(tau_p, l_a)` (`ehin_p`)!
    c_dq = sp_a.col("dq", np.full(m_at, g.d_q, dtype=np.int64), phase=1)
    sp_a.zero(c_dq.ex - c_nq.ex * c_hd.ex, tag="atn.dq_eq")
    c_eemb = sp_a.col("eemb", np.full(m_at, g.e_emb_biased, dtype=np.int64), phase=1)
    LG.bind_scalar_from_space(cir, dst_sp=sp_a, dst_col=c_eemb, src_vec=cfg_cols[3].vec, src_offset=3, tag="atn.cfg_eemb")
    lpos_a = (wit.attn_l > 0).astype(np.uint8)
    lpos_sl = np.where(lpos_a == 1, wit.attn_l - 1, 0).astype(np.int64)
    c_lpos = sp_a.col("lpos", lpos_a, phase=1)
    c_lpos_sl = sp_a.col("lpos_sl", lpos_sl, phase=1)
    sp_a.zero(c_lpos.ex * (c_lpos.ex - Z.Ex.const(1)), tag="atn.lpos_bool")
    sp_a.zero((Z.Ex.const(1) - c_lpos.ex) * c_la.ex, tag="atn.lpos_z")
    sp_a.zero(c_lpos_sl.ex - c_lpos.ex * (c_la.ex - Z.Ex.const(1)), tag="atn.lpos_gt0")
    LG.range_check_exact_bits(cir, sp_a, "atn.lpos_sl", c_lpos_sl, lpos_sl, 10)
    ehinp_b_arr = np.array([o["ehin_b"] for o in wit.attn_st_p_open], dtype=np.int64)
    ehinp_ex = _view_p2_hdr(c_stp_msg[3], sp_stp, st_hdr_r, s_a_vars)
    sp_a.zero((Z.Ex.const(1) - c_lpos.ex) * (ehin_ex - c_eemb.ex), tag="atn.ehin_l0_eq")
    sp_a.zero((Z.Ex.const(1) - c_lpos.ex) * (ehinp_ex - c_eemb.ex), tag="atn.ehinp_l0_eq")

    av_k_ex = Z.Ex.atom(Z.IndexP(sp_av.vars("k"), 1))
    k_grid_av = np.broadcast_to(np.arange(kt, dtype=np.int64)[None, :], (m_at, kt))
    dm_a = np.full(m_at, g.d_model, dtype=np.int64)
    dq_a = np.full(m_at, g.d_q, dtype=np.int64)
    LG.add_prefix_zero_pad_check(
        cir, sp_av, tag="atn.dm_pad",
        coord_ex=av_k_ex, coord_vals_1d=k_grid_av.reshape(-1),
        bound_ex_on_vec=Z.Ex.atom(Z.View(c_dm.vec, varmap=sp_av.vars("s"))),
        bound_vals_1d=np.repeat(dm_a, kt),
        max_bits=max(13, k_bits + 1),
        zero_cols=[("hinq", c_hinq), ("hmidq", c_hmidq), ("hinp", c_hinp), ("xq", c_xq), ("xp", c_xp)],
    )
    LG.add_prefix_zero_pad_check(
        cir, sp_av, tag="atn.dq_pad",
        coord_ex=av_k_ex, coord_vals_1d=k_grid_av.reshape(-1),
        bound_ex_on_vec=Z.Ex.atom(Z.View(c_dq.vec, varmap=sp_av.vars("s"))),
        bound_vals_1d=np.repeat(dq_a, kt),
        max_bits=max(13, k_bits + 1),
        zero_cols=[("oaq", c_oaq)],
    )
    LG.add_canonical_dyadic_scale_check(
        cir, tag="atn.ehin_can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_av,
        slot_vmap_on_vec=sp_av.vars("s"), ind0_on_vec=sp_av.ind(k=0),
        abs_ex_on_vec=c_hinq_abs.ex, abs_2d=np.abs(hin_q_2d.astype(np.int64)),
        e_b_1d=ehin_b_arr, e_b_ex=ehin_ex, e_min_b=40, e_max_b=88, min_canonical_mag=4096,
        v_alpha_item=v_aa, coord_bounds=[("k", av_k_ex, k_grid_av, c_dm.ex, dm_a, max(12, k_bits))],
        c_gate=c_lpos, gate_1d=lpos_a, enforce_vec_max_mag=8191,
    )
    LG.add_canonical_dyadic_scale_check(
        cir, tag="atn.ehinp_can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_av,
        slot_vmap_on_vec=sp_av.vars("s"), ind0_on_vec=sp_av.ind(k=0),
        abs_ex_on_vec=c_hinp_abs.ex, abs_2d=np.abs(hin_p_2d.astype(np.int64)),
        e_b_1d=ehinp_b_arr, e_b_ex=ehinp_ex, e_min_b=40, e_max_b=88, min_canonical_mag=4096,
        v_alpha_item=v_aa, coord_bounds=[("k", av_k_ex, k_grid_av, c_dm.ex, dm_a, max(12, k_bits))],
        c_gate=c_lpos, gate_1d=lpos_a, enforce_vec_max_mag=8191,
    )
    LG.add_canonical_dyadic_scale_check(
        cir, tag="atn.ehmid_can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_av,
        slot_vmap_on_vec=sp_av.vars("s"), ind0_on_vec=sp_av.ind(k=0),
        abs_ex_on_vec=c_hmidq_abs.ex, abs_2d=np.abs(hmid_q_2d.astype(np.int64)),
        e_b_1d=ehmid_b_arr, e_b_ex=ehmid_ex, e_min_b=40, e_max_b=88, min_canonical_mag=4096,
        v_alpha_item=v_aa, coord_bounds=[("k", av_k_ex, k_grid_av, c_dm.ex, dm_a, max(12, k_bits))],
    )
    LG.add_canonical_dyadic_scale_check(
        cir, tag="atn.eo_can", n_items=m_at, sp_slot=sp_a, sp_vec=sp_av,
        slot_vmap_on_vec=sp_av.vars("s"), ind0_on_vec=sp_av.ind(k=0),
        abs_ex_on_vec=c_oaq_abs.ex, abs_2d=np.abs(oa_q_2d.astype(np.int64)),
        e_b_1d=eo_b_arr, e_b_ex=eo_ex, e_min_b=40, e_max_b=88, min_canonical_mag=4096,
        v_alpha_item=v_aa, coord_bounds=[("k", av_k_ex, k_grid_av, c_dq.ex, dq_a, max(12, k_bits))],
    )

    def _fill_attn_p10(r_gemm, pw_blk_arr, pw_lane_arr):
        v_aa.vals = LG.eval_pow_arr(r_gemm, m_at)
        v_arow.vals = LG.eval_pow_arr(r_gemm, m_at * t_o)
        v_ahd.vals = LG.eval_pow_arr(r_gemm, m_at * hd_max)
        v_atau.vals = LG.eval_pow_arr(r_gemm, m_at * t_pad)
        v_akv.vals = LG.eval_pow_arr(r_gemm, n_kv_items)
        for v_pf, n_pf in pow_fills:
            v_pf.vals = LG.eval_pow_arr(r_gemm, n_pf)
        for fn in p10_fillers:
            fn(pw_blk_arr, pw_lane_arr)

    return _fill_attn_p10
