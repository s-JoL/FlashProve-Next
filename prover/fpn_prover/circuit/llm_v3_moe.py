# SPDX-License-Identifier: Apache-2.0
"""Unified Dense + Sparse-MoE FFN Sublayer (`sp_ffn_sub`) of the ONE `LLM_INFERENCE_V2` circuit + Attention-Sink gadget.

`compile_unified_moe_sublayer` is the ONLY FFN sublayer compiled by `llm_v3.compile_and_prove_llm_v3` (there is NO
separate dense MLP sublayer, NO standalone MoE statement, NO free `spot_seed`, NO public `n_tok`).  ONE
static descriptor serves EVERY family: a dense model is the `is_moe = 0` instance (`E = 0`, `top_k = 0`, the dense MLP
in the always-on shared slot with weight `1.0`); Qwen3-MoE-FP8 (`E = 128`, top-8, softmax renorm), gpt-oss MXFP4
(`E = 32`, top-4, folded router / expert biases, clamped GLU) and DeepSeek / GLM (shared experts, softmax-over-all or
sigmoid + `e_score_correction_bias`, routed scaling) differ ONLY in private leaves opened from `Public(model_id)`.

For each of `m_mlp` stratified draws (50% prefill pool, 50% decode pool, derived in-circuit from `Public(spot_seed)`
under `DRAW_DOM_MLP` and the in-circuit token-chain bounds `tok_bounds`):
  1. opens `State(t, l)` and `State(t, l + 1)` from Quadrant `(0, 0)` of `Public(trace_root)` and the dense-ABI
     `post_attention_layernorm` leaf `norm_leaf[2 l + 1]`, verifying `RMSNorm(h_mid, gamma_post) -> x_mlp` (x_mlp is
     NOT a free input), and the private per-layer descriptor `DOM_MOE_LAYER[l]`;
  2. ROUTER GEMM over ALL `E_PAD = 128` rows with certified boxes; CERTIFIED TOP-K (`min_active sel >= tau >=
     max_inactive sel` over EVERY valid expert); exact Q14 routing weights (softmax / sigmoid, top-k / all / none);
  3. bijective slot <-> expert one-hot; per active routed slot and the shared / dense slot: Merkle-opens the expert's
     gate / up tiles (row slice `r_ff`) and ALL down K-chunks (row slice `r_d`), verifies the certified GEMMs, the
     SwiGLU / clamped GLU against the committed intermediate `a(t, l, slot, c)` opened from Quadrant `(0, 1)` of
     `Public(trace_root)` (slot id in word `b0 + 6`), and the exponent-aligned weighted combine;
  4. welds `h_in[t, l + 1] ~= h_mid[t, l] + y_moe` on the `r_d` slice (certified box).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backend import relation2 as R2
from ..backend.field import P
from . import dsl as G
from . import dsl as Z
from . import llm_v3_gadgets as LG
from . import poseidon2_merkle as P2M
from ..runtime import full_model_commit as FMC
from ..runtime import full_trace_commit as FTC

N_SLOTS = FMC.MOE_TOPK_MAX + 1   # trace slots per (t, l): routed 0..7, shared / dense 8
N_DRAWS_PER_ITEM = 8             # (t, l, r_ff_routed, r_ff_shared, r_d, 3 x unused == 0)
GPTOSS_ALPHA_NUM = 1743          # 1.702 ~= 1743 / 1024
GPTOSS_LIMIT_Q8 = 7 * 256


@dataclass(frozen=True)
class _UEnv:
    """Sublayer view of the public `FullInferenceEnvelope`."""
    menv: FMC.ModelEnvelope
    m_moe: int
    trace_tree_depth: int
    max_layers: int

    @property
    def n_vw(self) -> int:
        return self.menv.n_vec_data_blocks

    @property
    def n_a_blocks(self) -> int:
        return self.n_vw + 2

    @property
    def a_base(self) -> int:
        return 1 << (self.trace_tree_depth - 2)

    @property
    def n_router_tiles(self) -> int:
        return FMC.MOE_E_PAD // self.menv.t_o


def check_unified_envelope(env: FTC.FullInferenceEnvelope) -> None:
    menv = env.menv
    sk = menv.s_k_max
    if sk & (sk - 1):
        raise ValueError("s_k_max must be a power of two for the unified MoE sublayer")
    if FMC.MOE_E_PAD % menv.t_o or menv.t_o * menv.k_tile < FMC.MOE_E_PAD:
        raise ValueError("t_o must divide 128 and t_o * k_tile >= 128")


def unified_amlp_leaf_idx(env: FTC.FullInferenceEnvelope, n_layers: int, t: int, l: int, slot: int, c: int) -> int:
    """Quadrant `(0, 1)` leaf of the slot-indexed FFN intermediate `a(t, l, slot, c)`."""
    return (1 << (env.trace_tree_depth - 2)) + ((int(t) * n_layers + int(l)) * N_SLOTS + int(slot)) * env.menv.s_k_max + int(c)


def _canon_vec(v_real: np.ndarray, width: int) -> tuple[np.ndarray, int]:
    """Unique two-sided canonical dyadic quantisation of a slot intermediate, EXACTLY as constrained in-circuit
    (`add_canonical_dyadic_scale_check`: `|q| <= 8191`, `e_b in [40, 88]`, peak `>= 4096` unless `e_b == 88`; the
    all-zero vector sits at the ceiling `e_b = 88`)."""
    v = np.asarray(v_real, dtype=np.float64).reshape(1, -1)
    q, e = FTC.quantize_rows_dyadic(v.astype(np.float32), width, max_mag=FTC.DYN_MAX_QUANT_MAG, min_exp=-24, max_exp=24)
    return q.reshape(-1).astype(np.int64), int(e[0]) + FMC.SCALE_EXP_BIAS


canon_vec = _canon_vec


def _deq(q, eb):
    return np.asarray(q, dtype=np.float64) * np.ldexp(1.0, -(int(eb) - FMC.SCALE_EXP_BIAS))


# =====================================================================================================================
# Exact integer routing semantics (shared by the reference engine and the witness builder)
# =====================================================================================================================
def _sig14_int(q8: np.ndarray) -> np.ndarray:
    q8 = np.asarray(q8, dtype=np.int64)
    neg = (q8 < 0).astype(np.int64)
    dx = np.minimum(np.abs(q8), LG.EXP14_LEN - 1)
    e = LG.EXP14_TABLE[dx].astype(np.int64)
    num = LG.EXP14_SCALE * ((1 - neg) * LG.EXP14_SCALE + neg * e)
    return np.rint(num.astype(np.float64) / (LG.EXP14_SCALE + e).astype(np.float64)).astype(np.int64)


def _dyadic_rescale(b: np.ndarray, e_b: int, e_a: int) -> np.ndarray:
    """a ~= b * 2^{e_a - e_b} (round-half-away) in integers."""
    b = np.asarray(b, dtype=np.int64)
    if e_a >= e_b:
        return b << (e_a - e_b)
    sh = e_b - e_a
    return np.sign(b) * ((np.abs(b) + (1 << (sh - 1))) >> sh)


def route_ints(meta: dict, y_obs: np.ndarray, ey_b: int, cb_q: np.ndarray, ecb_b: int) -> dict:
    """Integer routing exactly as constrained in-circuit.  `y_obs`: (128,) router logits at biased exponent `ey_b`."""
    E, k = int(meta["n_experts"]), int(meta["top_k"])
    valid = (np.arange(FMC.MOE_E_PAD) < E).astype(np.int64)
    s8 = _dyadic_rescale(y_obs, ey_b, 8 + FMC.SCALE_EXP_BIAS)
    sig = _sig14_int(s8)
    etop = max(78, int(ecb_b))
    msig, mcb = 1 << (etop - 78), 1 << (etop - int(ecb_b))
    sel = np.where(int(meta["use_cbias"]) == 1, msig * sig + mcb * np.asarray(cb_q, dtype=np.int64), y_obs)
    order = sorted(range(E), key=lambda e: (-int(sel[e]), e))
    ids = order[:k]
    b = np.zeros(FMC.MOE_E_PAD, dtype=np.int64)
    b[ids] = 1
    ns = int(meta["norm_set"])
    N = valid * (b if ns == FMC.NORM_TOPK else (1 if ns == FMC.NORM_ALL else 0))
    s_ref = int(max(s8[e] for e in ids)) if ids else 0
    dxu = N * (s_ref - s8)
    esf = LG.EXP14_TABLE[np.minimum(dxu, LG.EXP14_LEN - 1)].astype(np.int64)
    rf = int(meta["route_fn"])
    fsel = (1 - rf) * esf + rf * sig
    D = int(np.sum(N * fsel)) + (LG.EXP14_SCALE if ns == FMC.NORM_NONE else 0)
    num = b * fsel * int(meta["rsf_q14"])
    w = (num + D // 2) // D
    return {"ids": ids, "b": b, "valid": valid, "s8": s8, "sig": sig, "sel": sel, "N": N, "s_ref": s_ref,
            "dxu": dxu, "esf": esf, "fsel": fsel, "D": D, "num": num, "w": w, "msig": msig, "mcb": mcb,
            "etop_cb": etop}



# =====================================================================================================================
# Reference FFN engine (the serving-engine semantics on the committed weights) with self-consistent cheat hooks
# =====================================================================================================================
def _act_real(g, u, act_kind):
    if int(act_kind) == FMC.ACT_GPTOSS:
        gc = np.minimum(g, 7.0)
        uc = np.clip(u, -7.0, 7.0)
        return (uc + 1.0) * gc / (1.0 + np.exp(-1.702 * gc))
    return g / (1.0 + np.exp(-g)) * u


def _int4_requant(Wd: np.ndarray) -> np.ndarray:
    """Symmetric per-output-row int4 (+-7) fake quantisation of a dequantised matrix (cheat model)."""
    sc = np.maximum(np.max(np.abs(Wd), axis=1, keepdims=True), 1e-12) / 7.0
    return np.clip(np.rint(Wd / sc), -7, 7) * sc


def _fp8_scale_pow2(Wd: np.ndarray, in_dim: int, blk: int = 128) -> np.ndarray:
    """Tampered FP8 block scales (cheat model): every `blk x blk` block's `scale_inv` (`amax / 448`, the E4M3
    quantiser's scale) is replaced by the nearest power of two (an MX/UE8M0-style scale-exponent compression), i.e. the
    block's dequantised values are multiplied by `2^round(log2 s) / s`.  Columns `>= in_dim` (folded bias / padding)
    are untouched."""
    W = np.array(Wd, dtype=np.float64, copy=True)
    for r0 in range(0, W.shape[0], blk):
        for c0 in range(0, in_dim, blk):
            b = W[r0:r0 + blk, c0:min(c0 + blk, in_dim)]
            am = float(np.max(np.abs(b))) if b.size else 0.0
            if am > 0.0:
                sc = am / 448.0
                b *= np.ldexp(1.0, int(np.rint(np.log2(sc)))) / sc
    return W


def _reconcile_captured_topk(
    mc: FMC.MoEModelCommitment,
    li: int,
    meta: dict,
    x_real: np.ndarray,
    ex_b: int,
    y_obs: np.ndarray,
    ey_r: int,
    cb_q: np.ndarray,
    ecb_b: int,
    rt: dict,
    captured_ids,
) -> tuple[np.ndarray, list[int], dict]:
    """Fail-closed reconciliation of a live serving engine's captured `expert_ids` against the circuit's EXACT
    certified router GEMM box (`moe.router`: `|y_obs - cen_q| <= gemm_certified_radius(W_r, x_aug)`) and strict
    non-negative top-k dominance (`moe.dom`: `min_active sel >= tau >= max_inactive sel`).

    * Never relaxes any circuit constraint.
    * Raises `ValueError` immediately if NO `y_obs` inside the exact certified GEMM box can make `captured_ids`
      top-k (e.g. an adversarial expert swap or a routing-semantics mismatch).
    * Succeeds ONLY for genuine BF16/FP32 rounding near-ties at the k-th / (k+1)-th boundary whose certified GEMM
      intervals genuinely overlap, returning the minimal-perturbation witness `y_adj` strictly inside the box."""
    from ..runtime.full_witness import gemm_certified_radius

    E, k = int(meta["n_experts"]), int(meta["top_k"])
    cap = [int(e) for e in captured_ids]
    if len(cap) != k or len(set(cap)) != k or any(e < 0 or e >= E for e in cap):
        raise ValueError(f"layer {li}: invalid captured expert_ids {cap} for E={E}, top_k={k}")

    menv = mc.menv
    kt = menv.k_tile
    d = mc.cfg_vals["d_model"]
    hb = int(meta["has_bias"])
    x_int = np.zeros(kt, dtype=np.int64)
    sc_x = np.ldexp(1.0, int(ex_b) - FMC.SCALE_EXP_BIAS)
    x_int[:d] = np.clip(
        np.rint(np.asarray(x_real, dtype=np.float32)[:d].astype(np.float64) * sc_x),
        -FMC.MAX_QUANT_MAG, FMC.MAX_QUANT_MAG,
    ).astype(np.int64)
    if hb:
        x_int[d] = 1 << (int(ex_b) - FMC.SCALE_EXP_BIAS)

    rt_i = meta["l_base"] + meta["router_off"]
    nrt = FMC.MOE_E_PAD // menv.t_o
    W_r = mc.tiles_i16[rt_i:rt_i + nrt].reshape(FMC.MOE_E_PAD, kt).astype(np.int64)
    cen_q = (W_r @ x_int) // 1024
    rad = gemm_certified_radius(W_r, x_int)
    lo = cen_q - rad
    hi = cen_q + rad

    cap_set = set(cap)
    use_cb = int(meta["use_cbias"]) == 1
    msig, mcb = int(rt["msig"]), int(rt["mcb"])
    cb_i = np.asarray(cb_q, dtype=np.int64)

    def _sel_of_y(y_arr: np.ndarray) -> np.ndarray:
        if not use_cb:
            return np.asarray(y_arr, dtype=np.int64)
        s8_ = _dyadic_rescale(y_arr, ey_r, 8 + FMC.SCALE_EXP_BIAS)
        return msig * _sig14_int(s8_) + mcb * cb_i

    sel_lo = _sel_of_y(lo)
    sel_hi = _sel_of_y(hi)
    inactive = [e for e in range(E) if e not in cap_set]
    lo_out_max = max((int(sel_lo[e]) for e in inactive), default=-(1 << 60))
    hi_in_min = min(int(sel_hi[e]) for e in cap_set)
    scale_inv = np.ldexp(1.0, -(ey_r - FMC.SCALE_EXP_BIAS))
    if lo_out_max > hi_in_min:
        dropped = sorted(set(rt["ids"]) - cap_set)
        added = sorted(cap_set - set(rt["ids"]))
        raise ValueError(
            f"layer {li}: captured expert_ids {sorted(cap)} CANNOT be top-{k} inside the circuit's certified "
            f"router GEMM box (certified={sorted(rt['ids'])}, added={added}, dropped={dropped}, "
            f"max_inactive_lo={lo_out_max} > min_active_hi={hi_in_min}, "
            f"logit_gap={float((lo_out_max - hi_in_min) * scale_inv):.5f})"
        )

    y_adj = np.clip(np.asarray(y_obs, dtype=np.int64), lo, hi)
    sel_cur = _sel_of_y(y_adj)
    cur_in_min = min(int(sel_cur[e]) for e in cap_set)
    cur_out_max = max((int(sel_cur[e]) for e in inactive), default=-(1 << 60))
    tau_sel = max(lo_out_max, min(hi_in_min, (cur_in_min + cur_out_max + 1) // 2))

    if not use_cb:
        for e in range(E):
            if e in cap_set and y_adj[e] < tau_sel:
                y_adj[e] = tau_sel
            elif e not in cap_set and y_adj[e] > tau_sel:
                y_adj[e] = tau_sel
    else:
        for e in range(E):
            if e in cap_set and int(sel_cur[e]) < tau_sel:
                a_lo, a_hi = int(y_adj[e]), int(hi[e])
                while a_lo < a_hi:
                    mid = (a_lo + a_hi) // 2
                    s_m = msig * int(_sig14_int(np.array([_dyadic_rescale(np.array([mid]), ey_r, 72)[0]]))[0]) + mcb * int(cb_i[e])
                    if s_m >= tau_sel:
                        a_hi = mid
                    else:
                        a_lo = mid + 1
                y_adj[e] = a_lo
            elif e not in cap_set and int(sel_cur[e]) > tau_sel:
                a_lo, a_hi = int(lo[e]), int(y_adj[e])
                while a_lo < a_hi:
                    mid = (a_lo + a_hi + 1) // 2
                    s_m = msig * int(_sig14_int(np.array([_dyadic_rescale(np.array([mid]), ey_r, 72)[0]]))[0]) + mcb * int(cb_i[e])
                    if s_m <= tau_sel:
                        a_lo = mid
                    else:
                        a_hi = mid - 1
                y_adj[e] = a_lo

    # Verify BOTH in-circuit invariants strictly before accepting reconciliation
    if not bool(np.all(np.abs(y_adj[:E] - cen_q[:E]) <= rad[:E])):
        raise ValueError(f"layer {li}: internal error — reconciled router y_obs outside certified GEMM box")
    sel_adj = _sel_of_y(y_adj)
    min_act = min(int(sel_adj[e]) for e in cap_set)
    max_inact = max((int(sel_adj[e]) for e in inactive), default=-(1 << 60))
    if min_act < max_inact:
        raise ValueError(
            f"layer {li}: captured expert_ids {sorted(cap)} failed strict dominance after box projection "
            f"(min_active={min_act} < max_inactive={max_inact})"
        )

    delta_int = np.abs(y_adj[:E] - np.asarray(y_obs[:E], dtype=np.int64))
    max_d_idx = int(np.argmax(delta_int))
    max_d_int = int(delta_int[max_d_idx])
    cap_ordered = sorted(cap, key=lambda e: (-int(sel_adj[e]), e))
    tie_info = {
        "layer": int(li),
        "certified_ids": sorted(int(e) for e in rt["ids"]),
        "captured_ids": sorted(cap),
        "max_delta_int": max_d_int,
        "max_delta_logit": float(max_d_int * scale_inv),
        "rad_at_max_delta": int(rad[max_d_idx]),
        "delta_over_rad": float(max_d_int / max(1, int(rad[max_d_idx]))),
    }
    return y_adj, cap_ordered, tie_info


def router_reconcile_only(mc: FMC.MoEModelCommitment, li: int, x_real: np.ndarray, ex_b: int, captured_ids) -> dict | None:
    """Router-only audit of one `(t, l)`: `None` when the engine's experts ARE the exact-integer certified top-k, the
    reconciliation record when they differ only by a genuine certified-box rounding near-tie; raises otherwise."""
    meta = mc.layer_meta[li]
    kt = mc.menv.k_tile
    d = mc.cfg_vals["d_model"]
    x_aug = np.zeros(kt, dtype=np.float64)
    x_aug[:d] = np.asarray(x_real, dtype=np.float64)[:d]
    if int(meta["has_bias"]):
        x_aug[d] = 1.0
    logits = mc.router_matrix(li) @ x_aug
    rt_i = meta["l_base"] + meta["router_off"]
    ey_r = int(mc.tile_meta[rt_i, 4]) + int(ex_b) - FMC.SCALE_EXP_BIAS - 10
    y_obs = np.rint(logits * np.ldexp(1.0, ey_r - FMC.SCALE_EXP_BIAS)).astype(np.int64)
    rb_i = meta["l_base"] + meta["rbias_off"]
    cb_q = mc.tiles_i16[rb_i].reshape(-1)[:FMC.MOE_E_PAD]
    ecb_b = int(mc.tile_meta[rb_i, 4])
    rt = route_ints(meta, y_obs, ey_r, cb_q, ecb_b)
    if sorted(int(e) for e in captured_ids) == sorted(int(e) for e in rt["ids"]):
        return None
    _y, _ids, info = _reconcile_captured_topk(mc, li, meta, x_real, ex_b, y_obs, ey_r, cb_q, ecb_b, rt, captured_ids)
    return info


def certified_topk_ids(mc: FMC.MoEModelCommitment, li: int, x_real: np.ndarray, ex_b: int) -> list[int]:
    """The circuit's certified router top-k of ONE token on the committed router (exactly the routing step of
    `moe_reference_forward`, without running any expert)."""
    kt = mc.menv.k_tile
    meta = mc.layer_meta[li]
    d = mc.cfg_vals["d_model"]
    x_aug = np.zeros(kt, dtype=np.float64)
    x_aug[:d] = np.asarray(x_real, dtype=np.float64)[:d]
    if int(meta["has_bias"]):
        x_aug[d] = 1.0
    logits = mc.router_matrix(li) @ x_aug
    rt_i = meta["l_base"] + meta["router_off"]
    ey_r = int(mc.tile_meta[rt_i, 4]) + int(ex_b) - FMC.SCALE_EXP_BIAS - 10
    y_obs = np.rint(logits * np.ldexp(1.0, ey_r - FMC.SCALE_EXP_BIAS)).astype(np.int64)
    rb_i = meta["l_base"] + meta["rbias_off"]
    cb_q = mc.tiles_i16[rb_i].reshape(-1)[:FMC.MOE_E_PAD]
    return [int(e) for e in route_ints(meta, y_obs, ey_r, cb_q, int(mc.tile_meta[rb_i, 4]))["ids"]]


def moe_reference_forward(mc: FMC.MoEModelCommitment, li: int, x_real: np.ndarray, ex_b: int,
                          cheat: dict | None = None, captured_ids=None, forced_ids=None,
                          a_override: dict | None = None) -> dict:
    """One FFN sublayer on the committed (dequantised) weights for ONE token: `x_real` is the engine's float
    `RMSNorm(h_mid, post_norm)` output and `ex_b` the committed post-norm exponent (router observations are taken at
    the exponent the circuit uses).  `cheat` keys (each a SELF-CONSISTENT degraded engine, all layers):
         `int4_expert`: e      -> expert e computed with int4-requantised gate/up/down whenever routed;
         `int4_all_experts`: 1 -> every routed expert int4-requantised;
         `drop_to_k`:  k'      -> only the first k' selected experts are run (renormalised among them);
         `wrong_expert`: (j, e') -> slot j is routed to the non-top-k expert e' (`-1`: the lowest-ranked expert);
         `zero_shared`: True   -> the shared expert is skipped;
         `int4_experts_from`: e0 -> every routed expert `e >= e0` int4-requantised (back-ranked experts);
         `int4_shared`: ("up",) -> the shared / dense FFN's listed matrices int4-requantised;
         `fp8_scale_pow2`: True -> every routed expert's FP8 `128 x 128` block `scale_inv` rounded to a power of two.
    `captured_ids`: the serving engine's chosen experts (honest path): accepted iff they are the certified top-k or a
    genuine certified-box rounding near-tie (`_reconcile_captured_topk`, fail closed).  `forced_ids`: the expert set a
    (cheating) engine actually ran -- recorded verbatim, NO reconciliation (the circuit must reject it).
    `a_override`: `{slot: (a_q, ea_b)}` committed slot intermediates (the trace's leaves) used instead of re-quantising.
    Slots are assigned in canonical ascending expert-id order (the circuit only requires a bijection)."""
    cheat = cheat or {}
    menv = mc.menv
    kt = menv.k_tile
    meta = mc.layer_meta[li]
    d = mc.cfg_vals["d_model"]
    hb = int(meta["has_bias"])
    x_aug = np.zeros(kt, dtype=np.float64)
    x_aug[:d] = np.asarray(x_real, dtype=np.float64)[:d]
    if hb:
        x_aug[d] = 1.0
    R = mc.router_matrix(li)
    logits = R @ x_aug
    rt_i = meta["l_base"] + meta["router_off"]
    ewr = int(mc.tile_meta[rt_i, 4])
    ey_r = ewr + int(ex_b) - FMC.SCALE_EXP_BIAS - 10
    y_obs = np.rint(logits * np.ldexp(1.0, ey_r - FMC.SCALE_EXP_BIAS)).astype(np.int64)
    rb_i = meta["l_base"] + meta["rbias_off"]
    cb_q = mc.tiles_i16[rb_i].reshape(-1)[:FMC.MOE_E_PAD]
    ecb_b = int(mc.tile_meta[rb_i, 4])
    rt = route_ints(meta, y_obs, ey_r, cb_q, ecb_b)
    ids = list(rt["ids"])
    tie_info = None
    if captured_ids is not None and meta["is_moe"] and not cheat:
        if sorted(int(e) for e in captured_ids) != sorted(int(e) for e in ids):
            y_obs, ids, tie_info = _reconcile_captured_topk(
                mc, li, meta, x_real, ex_b, y_obs, ey_r, cb_q, ecb_b, rt, captured_ids,
            )
            rt = route_ints(meta, y_obs, ey_r, cb_q, ecb_b)
            # On exact integer ties, preserve the reconciled captured set `ids`
            rt["ids"] = list(ids)
            logits = y_obs.astype(np.float64) * np.ldexp(1.0, -(ey_r - FMC.SCALE_EXP_BIAS))
    E = int(meta["n_experts"])
    wts = {}
    if ids:
        if int(meta["route_fn"]) == FMC.ROUTE_SIGMOID:
            f = 1.0 / (1.0 + np.exp(-logits[:E]))
        else:
            f = np.exp(logits[:E] - np.max(logits[:E]))
        if "wrong_expert" in cheat:
            j, e2 = cheat["wrong_expert"]
            if int(e2) < 0:
                e2 = sorted(range(E), key=lambda e: (-int(rt["sel"][e]), e))[-1]
            ids[j] = int(e2)
        if "drop_to_k" in cheat:
            ids = ids[:int(cheat["drop_to_k"])]
        if forced_ids is not None:
            ids = [int(e) for e in forced_ids]
        ids = sorted(int(e) for e in ids)
        ns = int(meta["norm_set"])
        den = float(np.sum(f[ids])) if ns == FMC.NORM_TOPK else (float(np.sum(f)) if ns == FMC.NORM_ALL else 1.0)
        for e in ids:
            wts[e] = float(f[e]) / den * (meta["rsf_q14"] / FMC.RSF_ONE_Q14)
    slots = {}
    y = np.zeros(d, dtype=np.float64)

    a_override = a_override or {}

    def _run(mats, ff, slot):
        g = mats["gate"][:ff] @ x_aug
        u = mats["up"][:ff] @ x_aug
        a = _act_real(g, u, meta["act_kind"])
        if slot in a_override:
            a_q, ea_b = np.asarray(a_override[slot][0], dtype=np.int64), int(a_override[slot][1])
        else:
            a_q, ea_b = _canon_vec(a, menv.s_k_max * kt)
        a_aug = _deq(a_q, ea_b)
        if hb:
            a_aug[ff] = 1.0
        yj = mats["down"][:d, :a_aug.shape[0]] @ a_aug[:mats["down"].shape[1]]
        return g, u, a, a_q, ea_b, yj

    for j, e in enumerate(ids):
        mats = mc.expert_matrices(li, "routed", e)
        if (cheat.get("int4_expert") == e or cheat.get("int4_all_experts")
                or ("int4_experts_from" in cheat and e >= int(cheat["int4_experts_from"]))):
            mats = {k: _int4_requant(v) for k, v in mats.items()}
        if cheat.get("fp8_scale_pow2"):
            mats = {k: _fp8_scale_pow2(v, d if k != "down" else int(meta["d_ffe"])) for k, v in mats.items()}
        g, u, a, a_q, ea_b, yj = _run(mats, meta["d_ffe"], j)
        slots[j] = {"expert": e, "g": g, "u": u, "a": a, "a_q": a_q, "ea_b": ea_b}
        y += wts[e] * yj
    if meta["has_shared"] and not cheat.get("zero_shared"):
        sm = mc.expert_matrices(li, "shared")
        if cheat.get("int4_shared"):                      # degraded dense / shared FFN: int4 gate / up / down
            sm = {k: (_int4_requant(v) if k in cheat["int4_shared"] else v) for k, v in sm.items()}
        g, u, a, a_q, ea_b, ysh = _run(sm, meta["d_ffs"], FMC.MOE_SHARED_SLOT)
        slots[FMC.MOE_SHARED_SLOT] = {"expert": 0, "g": g, "u": u, "a": a, "a_q": a_q, "ea_b": ea_b}
        y += ysh
    out = {"y": y, "slots": slots, "ids": ids, "router_y_obs": y_obs, "ey_r": ey_r, "route": rt}
    if tie_info is not None:
        out["router_tie_reconciled"] = tie_info
    return out


# =====================================================================================================================
# Small local gadgets (explicit item / slot var maps)
# =====================================================================================================================
def _fit(vars_list, nbits):
    v = list(vars_list)[:nbits]
    return v + [("const", 0)] * (nbits - len(v))


def _vw(col, src_vars, shift=0):
    return Z.Ex.atom(Z.View(col.vec, varmap=_fit(src_vars, col.vec.nbits), shift=shift))


def _hdr(col, sp_p2, r_idx: int, s_vars):
    r_bits = sp_p2.axes[1][1]
    s_bits = sp_p2.axes[0][1]
    r_fix = [("const", (r_idx >> b) & 1) for b in range(r_bits)]
    return Z.Ex.atom(Z.View(col.vec, varmap=r_fix + _fit(s_vars, s_bits)))


class _FlatMac:
    """`(s, o, k)` mac space seen as `(s, k_full = o * k_tile + k)` for packed-tile sponge binding."""

    def __init__(self, sp):
        self.nv = sp.nv
        self._sp = sp

    def sel(self):
        return self._sp.sel()

    def vars(self, ax):
        return (self._sp.vars("k") + self._sp.vars("o")) if ax == "k" else self._sp.vars("s")

    def ind(self, **kw):
        return self._sp.ind(o=0, k=0)


class _FlatChunks:
    """`(s = slot * sk + c, k)` space seen as `(slot, flat = c * k_tile + k)`."""

    def __init__(self, sp, cb):
        self.nv = sp.nv
        self._sp = sp
        self.cb = cb

    def sel(self):
        return self._sp.sel()

    def vars(self, ax):
        sv = self._sp.vars("s")
        return (self._sp.vars("k") + sv[:self.cb]) if ax == "k" else sv[self.cb:]


def _bool(sp, c, tag):
    sp.zero(c.ex * (c.ex - Z.Ex.const(1)), tag=tag)


def _bidir_lt(cir, sp, tag, c_flag, flag_vals, idx_ex, idx_vals, bound_ex, bound_vals, bits):
    """`flag == [idx < bound]` via a range-checked bidirectional slack."""
    f = np.asarray(flag_vals, dtype=np.int64)
    iv = np.asarray(idx_vals, dtype=np.int64)
    bv = np.asarray(bound_vals, dtype=np.int64)
    sl = np.where(f == 1, bv - 1 - iv, iv - bv).astype(np.int64)
    c_sl = sp.col(f"{tag}.sl", sl, phase=1)
    sp.zero(c_sl.ex - (c_flag.ex * (bound_ex - Z.Ex.const(1) - idx_ex) + (Z.Ex.const(1) - c_flag.ex) * (idx_ex - bound_ex)),
            tag=f"{tag}.bidir")
    LG.range_check_exact_bits(cir, sp, f"{tag}.sl", c_sl, sl, bits)


def _dyadic_pair(cir, *, tag, sp_item, sp_row, item_vars_on_row, e_a, e_b, e_a_ex, e_b_ex, c_a, a_flat, c_b, b_flat,
                 tol_a, tol_b, rows_per_item, gate_col=None, gate_vals=None):
    """`a / 2^{e_a} ~= b / 2^{e_b}` (optionally gated per item): exact power-of-two rescale with a 49-bit box."""
    ea = np.asarray(e_a, dtype=np.int64).reshape(-1)
    eb = np.asarray(e_b, dtype=np.int64).reshape(-1)
    g = np.ones(len(ea), dtype=np.int64) if gate_vals is None else np.asarray(gate_vals, dtype=np.int64)
    etop = g * np.maximum(ea, eb)
    da, db = g * (etop - ea), g * (etop - eb)
    c_etop = sp_item.col(f"{tag}.etop", etop, phase=1)
    c_da = sp_item.col(f"{tag}.da", da, phase=1)
    c_db = sp_item.col(f"{tag}.db", db, phase=1)
    gi = Z.Ex.const(1) if gate_col is None else gate_col.ex
    sp_item.zero(c_da.ex - gi * (c_etop.ex - e_a_ex), tag=f"{tag}.da_eq")
    sp_item.zero(c_db.ex - gi * (c_etop.ex - e_b_ex), tag=f"{tag}.db_eq")
    if gate_col is not None:
        sp_item.zero((Z.Ex.const(1) - gi) * c_etop.ex, tag=f"{tag}.etop_off")
    sp_item.zero(c_da.ex * c_db.ex, tag=f"{tag}.min_zero")
    ma, c_ma = LG.add_pow2_u5_col(sp_item, f"{tag}.ma", da, c_da.ex)
    mb, c_mb = LG.add_pow2_u5_col(sp_item, f"{tag}.mb", db, c_db.ex)
    ma_r, mb_r = _vw(c_ma, item_vars_on_row), _vw(c_mb, item_vars_on_row)
    rep = lambda v: np.repeat(np.asarray(v, dtype=np.int64), rows_per_item)  # noqa: E731
    tol = tol_a * rep(ma) + tol_b * rep(mb)
    err = rep(ma) * np.asarray(a_flat, dtype=np.int64) - rep(mb) * np.asarray(b_flat, dtype=np.int64)
    spv = rep(g) * (tol + err)
    smv = rep(g) * (tol - err)
    if not Z.FORCE and (int(spv.min()) < 0 or int(smv.min()) < 0):
        raise Z.ProofError(f"{tag}: dyadic pair mismatch (min sp={int(spv.min())}, sm={int(smv.min())})")
    c_sp = sp_row.col(f"{tag}.sp", spv, phase=1)
    c_sm = sp_row.col(f"{tag}.sm", smv, phase=1)
    tol_ex = Z.Ex.const(tol_a) * ma_r + Z.Ex.const(tol_b) * mb_r
    d_ex = ma_r * c_a.ex - mb_r * c_b.ex
    g_ex = Z.Ex.const(1) if gate_col is None else _vw(gate_col, item_vars_on_row)
    sp_row.zero(c_sp.ex - g_ex * (tol_ex + d_ex), tag=f"{tag}.p")
    sp_row.zero(c_sm.ex - g_ex * (tol_ex - d_ex), tag=f"{tag}.m")
    LG.range_check(cir, sp_row, f"{tag}.sp", c_sp, spv, LG.N_LIMBS_U49)
    LG.range_check(cir, sp_row, f"{tag}.sm", c_sm, smv, LG.N_LIMBS_U49)


def _exp14_capped(cir, sp, tag, c_dx, dx_vals):
    """`esf = exp14(min(dx, EXP14_LEN - 1))` for `0 <= dx < 2^28` (exact table lookup)."""
    dx = np.asarray(dx_vals, dtype=np.int64)
    hi = (dx >= LG.EXP14_LEN - 1).astype(np.int64)
    dxc = np.minimum(dx, LG.EXP14_LEN - 1)
    cap = np.where(hi == 0, (LG.EXP14_LEN - 1) - dxc, 0)
    ov = np.where(hi == 1, dx - (LG.EXP14_LEN - 1), 0)
    e = LG.EXP14_TABLE[dxc].astype(np.int64)
    c_hi = sp.col(f"{tag}.hi", hi, phase=1)
    c_dxc = sp.col(f"{tag}.dxc", dxc, phase=1)
    c_cap = sp.col(f"{tag}.cap", cap, phase=1)
    c_ov = sp.col(f"{tag}.ov", ov, phase=1)
    c_e = sp.col(f"{tag}.e", e, phase=1)
    one = Z.Ex.const(1)
    L1 = Z.Ex.const(LG.EXP14_LEN - 1)
    _bool(sp, c_hi, f"{tag}.hi_bool")
    sp.zero((one - c_hi.ex) * (c_dxc.ex - c_dx.ex), tag=f"{tag}.dxc_lo")
    sp.zero(c_hi.ex * (c_dxc.ex - L1), tag=f"{tag}.dxc_hi")
    sp.zero(c_cap.ex - (one - c_hi.ex) * (L1 - c_dxc.ex), tag=f"{tag}.cap_eq")
    sp.zero(c_ov.ex - c_hi.ex * (c_dx.ex - L1), tag=f"{tag}.ov_eq")
    LG.range_check(cir, sp, f"{tag}.cap", c_cap, cap, LG.N_LIMBS_U14)
    LG.range_check(cir, sp, f"{tag}.ov", c_ov, ov, LG.N_LIMBS_U28)
    cir.lookup("exp14", sp.nv, [c_dxc.ex, c_e.ex, Z.Ex.const(1)], sel=sp.sel(),
               vals=[dxc, e, np.ones(sp.content, dtype=np.int64)], sel_vals=np.ones(sp.content, dtype=np.int64))
    return c_e, e


def _sig14(cir, sp, tag, c_q8, q8_vals):
    """`sig14 = round(2^14 * sigmoid(q8 / 256))` (exp14 table + exact rational rounding box)."""
    q8 = np.asarray(q8_vals, dtype=np.int64)
    neg = (q8 < 0).astype(np.int64)
    ab = np.abs(q8)
    c_neg = sp.col(f"{tag}.neg", neg, phase=1)
    c_abs = sp.col(f"{tag}.abs", ab, phase=1)
    _bool(sp, c_neg, f"{tag}.neg_bool")
    sp.zero(c_q8.ex - (Z.Ex.const(1) - Z.Ex.const(2) * c_neg.ex) * c_abs.ex, tag=f"{tag}.sign")
    LG.range_check(cir, sp, f"{tag}.abs", c_abs, ab, LG.N_LIMBS_U28)
    c_e, e = _exp14_capped(cir, sp, f"{tag}.x", c_abs, ab)
    S = LG.EXP14_SCALE
    num = S * ((1 - neg) * S + neg * e)
    sig = np.rint(num.astype(np.float64) / (S + e).astype(np.float64)).astype(np.int64)
    err = (S + e) * sig - num
    c_sig = sp.col(f"{tag}.sig", sig, phase=1)
    c_sp = sp.col(f"{tag}.sp", S + err, phase=1)
    c_sm = sp.col(f"{tag}.sm", S - err, phase=1)
    num_ex = Z.Ex.const(S) * ((Z.Ex.const(1) - c_neg.ex) * Z.Ex.const(S) + c_neg.ex * c_e.ex)
    lhs = (Z.Ex.const(S) + c_e.ex) * c_sig.ex
    sp.zero(c_sp.ex - (Z.Ex.const(S) + lhs - num_ex), tag=f"{tag}.p")
    sp.zero(c_sm.ex - (Z.Ex.const(S) - lhs + num_ex), tag=f"{tag}.m")
    LG.range_check_exact_bits(cir, sp, f"{tag}.sig", c_sig, sig, 15)
    LG.range_check(cir, sp, f"{tag}.sp", c_sp, S + err, LG.N_LIMBS_U21)
    LG.range_check(cir, sp, f"{tag}.sm", c_sm, S - err, LG.N_LIMBS_U21)
    return c_sig, sig


def _floor_div(cir, sp, tag, num_ex, num_vals, div: int, q_bits: int, bias: int = 0):
    """`num = div * q + r`, `0 <= r < div` (power-of-two `div`), `q + bias` in `q_bits` bits."""
    nv_ = np.asarray(num_vals, dtype=object)
    q = np.array([int(v) // div for v in nv_], dtype=np.int64)
    r = np.array([int(v) - div * (int(v) // div) for v in nv_], dtype=np.int64)
    c_q = sp.col(f"{tag}.q", q, phase=1)
    c_r = sp.col(f"{tag}.r", r, phase=1)
    sp.zero(num_ex - (Z.Ex.const(div) * c_q.ex + c_r.ex), tag=f"{tag}.div")
    LG.range_check_exact_bits(cir, sp, f"{tag}.r", c_r, r, div.bit_length() - 1)
    c_qb = sp.col(f"{tag}.qb", q + bias, phase=1)
    sp.zero(c_qb.ex - (c_q.ex + Z.Ex.const(bias % P)), tag=f"{tag}.bias")
    LG.range_check_exact_bits(cir, sp, f"{tag}.qb", c_qb, q + bias, q_bits)
    return c_q, q


class _Alphas:
    """Phase-10 challenge power vectors (filled after the Phase-1 commitment)."""

    def __init__(self, cir, ch):
        self.cir, self.ch, self.vecs = cir, ch, []

    def new(self, name, n, nbits=None):
        nb = max(LG.safe_bits(n, min_bits=6), nbits or 0)
        v = LG.add_pow_vec(self.cir, name, nb, n, self.ch)
        self.vecs.append((v, n))
        return v

    def fill(self, r):
        for v, n in self.vecs:
            v.vals = LG.eval_pow_arr(r, n)


# =====================================================================================================================

# =====================================================================================================================
# Expert block (routed slots (item, j) or the shared / dense slot item)
# =====================================================================================================================
def _expert_block(ctx, cir, *, tag, env, routed: bool, sp_sl, jb: int, n_sl: int, slot_rows: list, mc, io,
                  it_cols: dict, sp_mv, c_xaug, xaug_2d, c_xaug_abs, c_act, act_v, c_eid, eid_v, c_w, w_v,
                  sp_yr, v_ayr, alph, binders, pub_model_id, pub_io_root, p2_B):
    """`slot_rows[s] = (item, t, l, j_io, expert, rff, rd)` for each slot of this block.  Returns per-item-row
    `(c_dcen, c_dadot, dcen_2d, dadot_2d, ...)` partial weighted sums (Q14 weights x aligned multipliers)."""
    menv = env.menv
    kt, t_o, skm = menv.k_tile, menv.t_o, menv.s_k_max
    kb = (kt - 1).bit_length()
    ob = (t_o - 1).bit_length()
    cb = (skm - 1).bit_length()
    m = env.m_moe
    n_w_db = menv.n_w_data_blocks
    ib_ = max(1, (m - 1).bit_length())
    sbs = LG.safe_grid_s_bits(n_sl, kt, min_s_bits=max(1, jb + ib_))
    sv = sp_sl.vars("s")
    item_v = sv[jb:]
    one = Z.Ex.const(1)
    pref = "e" if routed else "s"
    op_g, op_u, op_d = (FMC.OP_EGATE, FMC.OP_EUP, FMC.OP_EDOWN) if routed else (FMC.OP_SGATE, FMC.OP_SUP, FMC.OP_SDOWN)
    it = [r[0] for r in slot_rows]
    lm_ = [mc.layer_meta[r[2]] for r in slot_rows]
    nff_v = np.array([x[f"nff_{pref}"] for x in lm_], dtype=np.int64)
    sk_v = np.array([x[f"sk_{pref}"] for x in lm_], dtype=np.int64)
    dff_v = np.array([x[f"d_ff{pref}"] for x in lm_], dtype=np.int64)
    hb_v = np.array([x["has_bias"] for x in lm_], dtype=np.int64)
    ak_v = np.array([x["act_kind"] for x in lm_], dtype=np.int64)
    act = np.asarray(act_v, dtype=np.int64)

    # ---- slot-level copies of item columns
    def _sl(nm, vals):
        c = sp_sl.col(f"{tag}.{nm}", np.asarray(vals, dtype=np.int64), phase=1)
        sp_sl.zero(c.ex - _vw(it_cols[nm], item_v), tag=f"{tag}.{nm}_eq")
        return c

    names = ["t", "l", "lbase", f"boff_{pref}", f"tpe_{pref}", f"nff_{pref}", f"sk_{pref}", f"dff_{pref}",
             f"rff_{pref}", "rd", "ex_b", "hb", "ak", "nl"]
    vals_map = {
        "t": [r[1] for r in slot_rows], "l": [r[2] for r in slot_rows], "lbase": [x["l_base"] for x in lm_],
        f"boff_{pref}": [x["eoff"] if routed else x["soff"] for x in lm_],
        f"tpe_{pref}": [x["tpe"] if routed else 0 for x in lm_], f"nff_{pref}": nff_v, f"sk_{pref}": sk_v,
        f"dff_{pref}": dff_v, f"rff_{pref}": [r[5] for r in slot_rows], "rd": [r[6] for r in slot_rows],
        "ex_b": [it_cols["ex_b_vals"][r[0]] for r in slot_rows], "hb": hb_v, "ak": ak_v,
        "nl": [io.n_layers] * n_sl,
    }
    S = {nm: _sl(nm, vals_map[nm]) for nm in names}
    rff_v = np.array(vals_map[f"rff_{pref}"], dtype=np.int64)
    rd_v = np.array(vals_map["rd"], dtype=np.int64)
    ex_v = np.array(vals_map["ex_b"], dtype=np.int64)

    # ---- expert base & leaf indices
    eid = np.asarray(eid_v, dtype=np.int64)
    ebase = np.array(vals_map["lbase"], dtype=np.int64) + np.array(vals_map[f"boff_{pref}"], dtype=np.int64) \
        + eid * np.array(vals_map[f"tpe_{pref}"], dtype=np.int64)
    c_ebase = sp_sl.col(f"{tag}.ebase", ebase, phase=1)
    sp_sl.zero(c_ebase.ex - (S["lbase"].ex + S[f"boff_{pref}"].ex + c_eid.ex * S[f"tpe_{pref}"].ex), tag=f"{tag}.ebase_eq")
    g_idx = ebase + rff_v
    u_idx = ebase + nff_v + rff_v

    def _dummy(i):          # inactive slots open an arbitrary valid tile (never pinned, weight 0)
        return mc.layer_meta[slot_rows[i][2]]["l_base"] + mc.layer_meta[slot_rows[i][2]]["router_off"]

    g_open = [mc.open_tile(int(g_idx[i]) if act[i] else _dummy(i)) for i in range(n_sl)]
    u_open = [mc.open_tile(int(u_idx[i]) if act[i] else _dummy(i)) for i in range(n_sl)]
    W_hdr = n_w_db

    def _region(nm, opens, n_items, min_s):
        msgs = np.stack([mc.tile_words(o["leaf_idx"]) for o in opens]).reshape(n_items, menv.n_w_blocks, 8)
        r = P2M.add_sponge_merkle_openings_region(
            ctx, f"{tag}.{nm}", n_items=n_items, n_sponge_blocks=menv.n_w_blocks, tree_depth=menv.weight_tree_depth,
            root_pub_atoms=pub_model_id, msg_words_3d=msgs, siblings_3d=np.stack([o["siblings"] for o in opens]),
            dir_bits_2d=np.stack([o["dir_bits"] for o in opens]), domain_sponge=FMC.DOM_W_TILE, min_s_bits=min_s,
            B=p2_B)
        return r, msgs

    (sp_g, _, cg_msg, _, cg_iacc, g_ml), g_msgs = _region("p2g", g_open, n_sl, sbs)
    (sp_u, _, cu_msg, _, cu_iacc, u_ml), u_msgs = _region("p2u", u_open, n_sl, sbs)
    for nm, spw, cm, ci, ml, op, idx_ex in (
        ("g", sp_g, cg_msg, cg_iacc, g_ml, op_g, c_ebase.ex + S[f"rff_{pref}"].ex),
        ("u", sp_u, cu_msg, cu_iacc, u_ml, op_u, c_ebase.ex + S[f"nff_{pref}"].ex + S[f"rff_{pref}"].ex),
    ):
        a_ex = c_act.ex
        sp_sl.zero(a_ex * (_hdr(ci, spw, ml, sv) - idx_ex), tag=f"{tag}.{nm}_iacc")
        sp_sl.zero(a_ex * (_hdr(cm[0], spw, W_hdr, sv) - idx_ex), tag=f"{tag}.{nm}_h0")
        sp_sl.zero(a_ex * (_hdr(cm[1], spw, W_hdr, sv) - Z.Ex.const(op)), tag=f"{tag}.{nm}_op")
        sp_sl.zero(a_ex * (_hdr(cm[2], spw, W_hdr, sv) - S["l"].ex), tag=f"{tag}.{nm}_l")
        sp_sl.zero(a_ex * (_hdr(cm[3], spw, W_hdr, sv) - S[f"rff_{pref}"].ex), tag=f"{tag}.{nm}_rs")
        sp_sl.zero(a_ex * _hdr(cm[4], spw, W_hdr, sv), tag=f"{tag}.{nm}_kc0")
        sp_sl.zero(a_ex * (_hdr(cm[4], spw, W_hdr + 1, sv) - c_eid.ex), tag=f"{tag}.{nm}_exp")

    # ---- x_aug replicated onto slots, gate / up certified GEMMs
    sp_sx = ctx.space(f"{tag}.sx", [("s", sbs), ("k", kb)], padded=False, content=n_sl * kt)
    xs_2d = np.stack([xaug_2d[i] for i in it])
    c_xs, _, c_xs_abs = LG.add_signed_i14_col(cir, sp_sx, f"{tag}.xs", xs_2d.reshape(-1))
    sp_sx.zero(c_xs.ex - _vw(c_xaug, sp_sx.vars("k") + sp_sx.vars("s")[jb:]), tag=f"{tag}.xs_eq")
    wg_3d = np.stack([o["w_tile"] for o in g_open])
    wu_3d = np.stack([o["w_tile"] for o in u_open])
    raw_g = np.einsum("sok,sk->so", wg_3d, xs_2d)
    raw_u = np.einsum("sok,sk->so", wu_3d, xs_2d)
    ewg = np.array([o["ew_biased"] for o in g_open], dtype=np.int64)
    ewu = np.array([o["ew_biased"] for o in u_open], dtype=np.int64)
    eg_b = ewg + ex_v - FMC.SCALE_EXP_BIAS - 10
    eu_b = ewu + ex_v - FMC.SCALE_EXP_BIAS - 10
    gobs = raw_g // 1024
    uobs = raw_u // 1024
    for i, r in enumerate(slot_rows):
        if act[i]:
            sl = io.rec(r[1], r[2])["slots"].get(r[3])
            if sl is None:            # the engine skipped this slot (cheat): it claims an all-zero computation
                sl = {"g": np.zeros(int(nff_v[i]) * t_o), "u": np.zeros(int(nff_v[i]) * t_o)}
            sc_g = np.ldexp(1.0, int(eg_b[i]) - FMC.SCALE_EXP_BIAS)
            sc_u = np.ldexp(1.0, int(eu_b[i]) - FMC.SCALE_EXP_BIAS)
            gobs[i] = np.rint(sl["g"][r[5] * t_o:(r[5] + 1) * t_o] * sc_g).astype(np.int64)
            uobs[i] = np.rint(sl["u"][r[5] * t_o:(r[5] + 1) * t_o] * sc_u).astype(np.int64)
    n_sl_slices = (skm * kt) // t_o
    v_arow = alph.new(f"{tag}.arow", n_sl * t_o, nbits=ob + max(LG.safe_grid_s_bits(n_sl, t_o * kt, min_s_bits=sbs), sbs))
    v_asl = alph.new(f"{tag}.asl", n_sl, nbits=LG.safe_grid_s_bits(n_sl, n_sl_slices, min_s_bits=sp_sl.nv))
    sp_gmac, sp_grow, c_wg, c_gobs, _, _, _, _ = LG.add_gemm_tiles_check(
        ctx, cir, name=f"{tag}.gate", n_items=n_sl, t_o=t_o, k_tile=kt, w_tiles_3d=wg_3d, sp_x=sp_sx, c_x=c_xs,
        c_xabs=c_xs_abs, x_2d=xs_2d, y_obs_2d=gobs, v_alpha_row=v_arow)
    sp_umac, _, c_wu, c_uobs, _, _, _, _ = LG.add_gemm_tiles_check(
        ctx, cir, name=f"{tag}.up", n_items=n_sl, t_o=t_o, k_tile=kt, w_tiles_3d=wu_3d, sp_x=sp_sx, c_x=c_xs,
        c_xabs=c_xs_abs, x_2d=xs_2d, y_obs_2d=uobs, v_alpha_row=v_arow)
    v_ag = alph.new(f"{tag}.ag", n_sl, nbits=max(sp_g.axes[0][1], sp_gmac.axes[0][1]))
    for nm, spm, cw, spr, cm, msgs in (("wg", sp_gmac, c_wg, sp_g, cg_msg, g_msgs), ("wu", sp_umac, c_wu, sp_u, cu_msg, u_msgs)):
        binders.append(LG.bind_packed_i15_to_sponge(
            cir, tag=f"{tag}.rlc_{nm}", n_items=n_sl, sp_vec=_FlatMac(spm), c_val=cw, sp_p2=spr, c_p2_msg=cm,
            r_blk_offset=0, n_blk=n_w_db, v_alpha_item=v_ag, v_pw_blk=binders.v_pw_blk, v_pw_lane=binders.v_pw_lane,
            ch_lane=binders.ch_lane, p2_msgs_slice_3d=msgs[:, :n_w_db, :]))

    # ---- IO a-leaves & down tiles over (slot, c)
    n_sc = n_sl * skm
    sbc_mc = max(LG.safe_bits(n_sc, min_bits=6), cb + max(1, jb + ib_))
    sbc = LG.safe_grid_s_bits(n_sc, kt, min_s_bits=cb + max(1, jb + ib_))
    a_open, d_open, cact = [], [], np.zeros(n_sc, dtype=np.int64)
    a_msgs = []
    for i, r in enumerate(slot_rows):
        _, t, l, jio = r[0], r[1], r[2], r[3]
        for c in range(skm):
            ao = io.open_a(t, l, jio, c)
            a_open.append(ao)
            a_msgs.append(ao["words"].reshape(env.n_a_blocks, 8))
            on = act[i] == 1 and c < sk_v[i]
            cact[i * skm + c] = 1 if on else 0
            di = (int(ebase[i]) + 2 * int(nff_v[i]) + int(rd_v[i]) * int(sk_v[i]) + min(c, int(sk_v[i]) - 1)) if act[i] else _dummy(i)
            d_open.append(mc.open_tile(di))
    a_msgs = np.stack(a_msgs)
    sp_pa, _, ca_msg, _, ca_iacc, a_ml = P2M.add_sponge_merkle_openings_region(
        ctx, f"{tag}.p2a", n_items=n_sc, n_sponge_blocks=env.n_a_blocks, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_io_root, msg_words_3d=a_msgs, siblings_3d=np.stack([o["siblings"] for o in a_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in a_open]), domain_sponge=FTC.DOM_TR_MLP, fixed_top_bits=(0, 1),
        min_s_bits=sbc, B=p2_B)
    (sp_pd, _, cd_msg, _, cd_iacc, d_ml), d_msgs = _region("p2d", d_open, n_sc, sbc)

    sp_mc = ctx.space(f"{tag}.sc", [("s", sbc_mc)], padded=False, content=n_sc)
    mv = sp_mc.vars("s")
    c_vars, slot_v_mc = mv[:cb], mv[cb:]
    c_idx_ex = Z.Ex.atom(Z.IndexP(c_vars, 1)) if cb else Z.Ex.const(0)
    c_grid = np.tile(np.arange(skm, dtype=np.int64), n_sl)
    rep = lambda v: np.repeat(np.asarray(v, dtype=np.int64), skm)  # noqa: E731
    c_cact = sp_mc.col(f"{tag}.cact", cact, phase=1)
    act_mc = _vw(c_act, slot_v_mc)
    sk_mc = _vw(S[f"sk_{pref}"], slot_v_mc)
    # cact == act * [c < sk]
    c_clt = sp_mc.col(f"{tag}.clt", (c_grid < rep(sk_v)).astype(np.int64), phase=1)
    _bool(sp_mc, c_clt, f"{tag}.clt_bool")
    _bidir_lt(cir, sp_mc, f"{tag}.clt", c_clt, (c_grid < rep(sk_v)).astype(np.int64), c_idx_ex, c_grid, sk_mc, rep(sk_v), 6)
    sp_mc.zero(c_cact.ex - act_mc * c_clt.ex, tag=f"{tag}.cact_eq")
    jio_ex = (Z.Ex.atom(Z.IndexP(slot_v_mc[:jb], 1)) if jb else Z.Ex.const(FMC.MOE_SHARED_SLOT))
    c_stl = sp_mc.col(f"{tag}.stl", rep([r[1] * io.n_layers + r[2] for r in slot_rows]), phase=1)
    sp_mc.zero(c_stl.ex - (_vw(S["t"], slot_v_mc) * _vw(S["nl"], slot_v_mc) + _vw(S["l"], slot_v_mc)), tag=f"{tag}.stl_eq")
    a_idx_ex = Z.Ex.const(env.a_base) + Z.Ex.const(skm) * (Z.Ex.const(N_SLOTS) * c_stl.ex + jio_ex) + c_idx_ex
    n_vw = env.n_vw
    sp_mc.zero(_hdr(ca_iacc, sp_pa, a_ml, mv) - a_idx_ex, tag=f"{tag}.a_iacc")
    sp_mc.zero(_hdr(ca_msg[0], sp_pa, n_vw, mv) - a_idx_ex, tag=f"{tag}.a_h0")
    sp_mc.zero(_hdr(ca_msg[1], sp_pa, n_vw, mv) - _vw(S["t"], slot_v_mc), tag=f"{tag}.a_t")
    sp_mc.zero(_hdr(ca_msg[2], sp_pa, n_vw, mv) - _vw(S["l"], slot_v_mc), tag=f"{tag}.a_l")
    sp_mc.zero(_hdr(ca_msg[3], sp_pa, n_vw, mv) - c_idx_ex, tag=f"{tag}.a_c")
    sp_mc.zero(_hdr(ca_msg[5], sp_pa, n_vw, mv) - Z.Ex.const(skm), tag=f"{tag}.a_skd")
    sp_mc.zero(_hdr(ca_msg[6], sp_pa, n_vw, mv) - jio_ex, tag=f"{tag}.a_j")
    ea_v = np.array([a_open[i * skm]["ea_b"] for i in range(n_sl)], dtype=np.int64)
    c_ea = sp_sl.col(f"{tag}.ea", ea_v, phase=1)
    sp_mc.zero(_hdr(ca_msg[4], sp_pa, n_vw, mv) - _vw(c_ea, slot_v_mc), tag=f"{tag}.a_ea")
    # down-tile header pins (gated by cact)
    c_rds = sp_sl.col(f"{tag}.rds", rd_v * sk_v, phase=1)
    sp_sl.zero(c_rds.ex - S["rd"].ex * S[f"sk_{pref}"].ex, tag=f"{tag}.rds_eq")
    d_idx_ex = _vw(c_ebase, slot_v_mc) + Z.Ex.const(2) * _vw(S[f"nff_{pref}"], slot_v_mc) + _vw(c_rds, slot_v_mc) + c_idx_ex
    for nm, ex in (("iacc", _hdr(cd_iacc, sp_pd, d_ml, mv) - d_idx_ex), ("h0", _hdr(cd_msg[0], sp_pd, W_hdr, mv) - d_idx_ex),
                   ("op", _hdr(cd_msg[1], sp_pd, W_hdr, mv) - Z.Ex.const(op_d)),
                   ("l", _hdr(cd_msg[2], sp_pd, W_hdr, mv) - _vw(S["l"], slot_v_mc)),
                   ("rs", _hdr(cd_msg[3], sp_pd, W_hdr, mv) - _vw(S["rd"], slot_v_mc)),
                   ("kc", _hdr(cd_msg[4], sp_pd, W_hdr, mv) - c_idx_ex),
                   ("exp", _hdr(cd_msg[4], sp_pd, W_hdr + 1, mv) - _vw(c_eid, slot_v_mc))):
        sp_mc.zero(c_cact.ex * ex, tag=f"{tag}.d_{nm}")

    # ---- a unpack, folded-bias augmentation, down GEMM
    sp_av = ctx.space(f"{tag}.av", [("s", sbc), ("k", kb)], padded=False, content=n_sc * kt)
    a_2d = np.stack([o["a"] for o in a_open]).astype(np.int64)
    c_a, _, c_a_abs = LG.add_signed_i14_col(cir, sp_av, f"{tag}.a", a_2d.reshape(-1), max_abs_bits=13)
    v_aa = alph.new(f"{tag}.aa", n_sc, nbits=max(sp_pa.axes[0][1], sbc))
    binders.append(LG.bind_packed_i15_to_sponge(
        cir, tag=f"{tag}.rlc_a", n_items=n_sc, sp_vec=sp_av, c_val=c_a, sp_p2=sp_pa, c_p2_msg=ca_msg, r_blk_offset=0,
        n_blk=n_vw, v_alpha_item=v_aa, v_pw_blk=binders.v_pw_blk, v_pw_lane=binders.v_pw_lane, ch_lane=binders.ch_lane,
        p2_msgs_slice_3d=a_msgs[:, :n_vw, :]))
    hb_sl = np.asarray(hb_v, dtype=np.int64) * act        # folded bias only on ACTIVE slots
    c_hba = sp_sl.col(f"{tag}.hba", hb_sl, phase=1)
    sp_sl.zero(c_hba.ex - S["hb"].ex * c_act.ex, tag=f"{tag}.hba_eq")
    dlt_a = hb_sl * (ea_v - FMC.SCALE_EXP_BIAS)
    c_dlta = sp_sl.col(f"{tag}.dlta", dlt_a, phase=1)
    sp_sl.zero(c_dlta.ex - c_hba.ex * (c_ea.ex - Z.Ex.const(FMC.SCALE_EXP_BIAS)), tag=f"{tag}.dlta_eq")
    pw_a, c_pwa = LG.add_pow2_u5_col(sp_sl, f"{tag}.pwa", dlt_a, c_dlta.ex)
    one_a = hb_sl * pw_a
    c_onea = sp_sl.col(f"{tag}.onea", one_a, phase=1)
    sp_sl.zero(c_onea.ex - c_hba.ex * c_pwa.ex, tag=f"{tag}.onea_eq")
    av_s = sp_av.vars("s")
    flat_ex = Z.Ex.atom(Z.IndexP(sp_av.vars("k") + av_s[:cb], 1))
    flat_grid = (np.repeat(c_grid, kt) * kt + np.tile(np.arange(kt, dtype=np.int64), n_sc)).astype(np.int64)
    isb = ((flat_grid == np.repeat(rep(dff_v), kt)) & (np.repeat(rep(hb_sl), kt) == 1)).astype(np.int64)
    c_isb = sp_av.col(f"{tag}.isb", isb, phase=1)
    _bool(sp_av, c_isb, f"{tag}.isb_bool")
    dff_av = _vw(S[f"dff_{pref}"], av_s[cb:])
    sp_av.zero(c_isb.ex * (flat_ex - dff_av), tag=f"{tag}.isb_pos")
    cir.sumzero(sp_av.nv, sp_av.sel() * _vw_alpha(v_asl, av_s[cb:]) * (
        c_isb.ex - Z.Ex.atom(Z.SelLt(sp_av.vars("k") + av_s[:cb], 1)) * _vw(c_hba, av_s[cb:])), eq_vars=(),
        tag=f"{tag}.isb_sum")
    a_aug = a_2d.reshape(-1) + isb * np.repeat(rep(one_a), kt)
    a_abs_aug = np.abs(a_2d.reshape(-1)) + isb * np.repeat(rep(one_a), kt)
    # `a` is already checked `|a| < 2^13` (`c_a_abs = |a|`) and zero-padded for `flat_grid >= dff`; `isb = 1` only at
    # `flat_grid == dff` with `one_a = hb * 2^{ea - 64} >= 0` (up to `2^24` when `max(|a|) <= 0.5`).  Disjoint supports
    # therefore give `|a_aug| = c_a_abs + c_isb * c_onea` identically without an `i14` ceiling on `one_a`.
    c_aaug = sp_av.col(f"{tag}.aaug", a_aug, phase=1)
    c_aaug_abs = sp_av.col(f"{tag}.aaug.abs", a_abs_aug, phase=1)
    sp_av.zero(c_aaug.ex - (c_a.ex + c_isb.ex * _vw(c_onea, av_s[cb:])), tag=f"{tag}.aaug_eq")
    sp_av.zero(c_aaug_abs.ex - (c_a_abs.ex + c_isb.ex * _vw(c_onea, av_s[cb:])), tag=f"{tag}.aaug_abs_eq")
    wd_3d = np.stack([o["w_tile"] for o in d_open])
    v_adrow = alph.new(f"{tag}.adrow", n_sc * t_o, nbits=ob + LG.safe_grid_s_bits(n_sc, t_o * kt, min_s_bits=sbc))
    sp_dmac, sp_drow, c_wd, _, c_dcen_r, c_dadot_r, dcen_q, dadot_q = LG.add_gemm_tiles_check(
        ctx, cir, name=f"{tag}.down", n_items=n_sc, t_o=t_o, k_tile=kt, w_tiles_3d=wd_3d, sp_x=sp_av, c_x=c_aaug,
        c_xabs=c_aaug_abs, x_2d=a_aug.reshape(n_sc, kt), y_obs_2d=None, v_alpha_row=v_adrow)
    v_ad = alph.new(f"{tag}.ad", n_sc, nbits=max(sp_pd.axes[0][1], sp_dmac.axes[0][1]))
    binders.append(LG.bind_packed_i15_to_sponge(
        cir, tag=f"{tag}.rlc_wd", n_items=n_sc, sp_vec=_FlatMac(sp_dmac), c_val=c_wd, sp_p2=sp_pd, c_p2_msg=cd_msg,
        r_blk_offset=0, n_blk=n_w_db, v_alpha_item=v_ad, v_pw_blk=binders.v_pw_blk, v_pw_lane=binders.v_pw_lane,
        ch_lane=binders.ch_lane, p2_msgs_slice_3d=d_msgs[:, :n_w_db, :]))

    # ---- exponent alignment & weighted fold onto item rows
    ewd = np.array([o["ew_biased"] for o in d_open], dtype=np.int64)
    eT = ewd + rep(ea_v)
    eTmax_it = it_cols["eTmax_vals"]
    de = np.where(cact == 1, rep([eTmax_it[i] for i in it]) - eT, 0).astype(np.int64)
    c_de = sp_mc.col(f"{tag}.de", de, phase=1)
    sp_mc.zero(c_de.ex - c_cact.ex * (_vw(it_cols["eTmax"], mv[cb + jb:]) - _hdr(cd_msg[5], sp_pd, W_hdr, mv)
                                      - _vw(c_ea, slot_v_mc)), tag=f"{tag}.de_eq")
    mul, c_mul = LG.add_pow2_u5_col(sp_mc, f"{tag}.mul", de, c_de.ex)
    wm = rep(w_v) * cact * mul
    c_wm = sp_mc.col(f"{tag}.wm", wm, phase=1)
    sp_mc.zero(c_wm.ex - _vw(c_w, slot_v_mc) * c_cact.ex * c_mul.ex, tag=f"{tag}.wm_eq")
    dc3 = dcen_q.reshape(n_sl, skm, t_o).astype(object)
    da3 = dadot_q.reshape(n_sl, skm, t_o).astype(object)
    wm2 = wm.reshape(n_sl, skm).astype(object)
    dcen_it = np.zeros((m, t_o), dtype=object)
    dadot_it = np.zeros((m, t_o), dtype=object)
    for i in range(n_sl):
        for c in range(skm):
            dcen_it[it[i]] += wm2[i, c] * dc3[i, c]
            dadot_it[it[i]] += wm2[i, c] * da3[i, c]
    c_dcen = sp_yr.col(f"{tag}.dcen", np.array([int(v) % P for v in dcen_it.reshape(-1)], dtype=np.uint64), phase=1)
    c_dadot = sp_yr.col(f"{tag}.dadot", np.array([int(v) % P for v in dadot_it.reshape(-1)], dtype=np.uint64), phase=1)
    drs = sp_drow.vars("s")
    first = Z.Ex.atom(Z.SelLt(drs[:cb + jb], 1)) if (cb + jb) else Z.Ex.const(1)
    yr_vm = sp_drow.vars("o") + drs[cb + jb:]
    ayr = _vw_alpha(v_ayr, yr_vm)
    wm_r = _vw(c_wm, drs)
    cir.sumzero(sp_drow.nv, sp_drow.sel() * ayr * (wm_r * c_dcen_r.ex - first * _vw(c_dcen, yr_vm)), eq_vars=(),
                tag=f"{tag}.dcen_fold")
    cir.sumzero(sp_drow.nv, sp_drow.sel() * ayr * (wm_r * c_dadot_r.ex - first * _vw(c_dadot, yr_vm)), eq_vars=(),
                tag=f"{tag}.dadot_fold")

    # ---- activation on the r_ff slice: SwiGLU (act_kind 0) or gpt-oss clamped GLU (act_kind 1)
    a_3d = a_2d.reshape(n_sl, skm * kt).reshape(n_sl, n_sl_slices, t_o)
    c_rff_sl = S[f"rff_{pref}"]
    rff_cl = np.minimum(rff_v, n_sl_slices - 1)
    _, [c_asl] = LG.add_onehot_slice_extract(
        ctx, cir, name=f"{tag}.asl", n_items=n_sl, n_slices=n_sl_slices, slice_w=t_o, sp_vec=_FlatChunks(sp_av, cb),
        c_vec_cols=[c_a], vec_arrays_3d=[a_3d], sp_slot=sp_sl, c_ridx=c_rff_sl, ridx_1d=rff_cl, v_alpha_item=v_asl,
        v_alpha_out=v_arow)
    asl_2d = a_3d[np.arange(n_sl), rff_cl]
    gro = sp_grow.vars("o") + sp_grow.vars("s")
    c_asl_g = sp_grow.col(f"{tag}.asl_g", asl_2d.reshape(-1), phase=1)
    sp_grow.zero(c_asl_g.ex - Z.Ex.atom(Z.View(c_asl.vec, varmap=_fit(gro, c_asl.vec.nbits))), tag=f"{tag}.asl_g_eq")
    c_uobs_g = sp_grow.col(f"{tag}.uobs_g", uobs.reshape(-1), phase=1)
    sp_grow.zero(c_uobs_g.ex - Z.Ex.atom(Z.View(c_uobs.vec, varmap=_fit(gro, c_uobs.vec.nbits))), tag=f"{tag}.uobs_g_eq")
    gsv = sp_grow.vars("s")
    eg_ex = _hdr(cg_msg[5], sp_g, W_hdr, sv) + S["ex_b"].ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10)
    eu_ex = _hdr(cu_msg[5], sp_u, W_hdr, sv) + S["ex_b"].ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10)
    # Q8 gate & up
    q8e = 8 + FMC.SCALE_EXP_BIAS
    gq8 = np.stack([_dyadic_rescale(gobs[i], int(eg_b[i]), q8e) for i in range(n_sl)])
    uq8 = np.stack([_dyadic_rescale(uobs[i], int(eu_b[i]), q8e) for i in range(n_sl)])
    c_gq8 = sp_grow.col(f"{tag}.gq8", gq8.reshape(-1), phase=1)
    c_uq8 = sp_grow.col(f"{tag}.uq8", uq8.reshape(-1), phase=1)
    for nm, cq, qv, eb_v, eb_ex, cobs, obs in (("gq8", c_gq8, gq8, eg_b, eg_ex, c_gobs, gobs),
                                                ("uq8", c_uq8, uq8, eu_b, eu_ex, c_uobs_g, uobs)):
        _dyadic_pair(cir, tag=f"{tag}.{nm}", sp_item=sp_sl, sp_row=sp_grow, item_vars_on_row=gsv,
                     e_a=np.full(n_sl, q8e), e_b=eb_v, e_a_ex=Z.Ex.const(q8e), e_b_ex=eb_ex, c_a=cq,
                     a_flat=qv.reshape(-1), c_b=cobs, b_flat=obs.reshape(-1), tol_a=1, tol_b=1, rows_per_item=t_o)
    # SwiGLU path (at gate/up observation exponents)
    c_sig, sig = _sig14(cir, sp_grow, f"{tag}.sg", c_gq8, gq8.reshape(-1))
    silu_q = (gobs.reshape(-1) * sig) // LG.EXP14_SCALE
    c_silu, _ = _floor_div(cir, sp_grow, f"{tag}.silu", c_gobs.ex * c_sig.ex, gobs.reshape(-1) * sig, LG.EXP14_SCALE, 29, 1 << 27)
    gu_q = (silu_q * uobs.reshape(-1)) // 1024
    c_gu, _ = _floor_div(cir, sp_grow, f"{tag}.gu", c_silu.ex * c_uobs_g.ex, silu_q * uobs.reshape(-1), 1024, 42, 1 << 40)
    egu_b = eg_b + eu_b - FMC.SCALE_EXP_BIAS - 10
    egu_ex = eg_ex + eu_ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10)
    g_swi = act * (1 - ak_v)
    g_oss = act * ak_v
    c_gswi = sp_sl.col(f"{tag}.gswi", g_swi, phase=1)
    c_goss = sp_sl.col(f"{tag}.goss", g_oss, phase=1)
    sp_sl.zero(c_gswi.ex - c_act.ex * (one - S["ak"].ex), tag=f"{tag}.gswi_eq")
    sp_sl.zero(c_goss.ex - c_act.ex * S["ak"].ex, tag=f"{tag}.goss_eq")
    _dyadic_pair(cir, tag=f"{tag}.swiglu", sp_item=sp_sl, sp_row=sp_grow, item_vars_on_row=gsv, e_a=ea_v, e_b=egu_b,
                 e_a_ex=c_ea.ex, e_b_ex=egu_ex, c_a=c_asl_g, a_flat=asl_2d.reshape(-1), c_b=c_gu,
                 b_flat=gu_q, tol_a=96, tol_b=96, rows_per_item=t_o, gate_col=c_gswi, gate_vals=g_swi)
    # gpt-oss path (Q8 / Q16)
    g8 = gq8.reshape(-1)
    hi = (g8 >= GPTOSS_LIMIT_Q8).astype(np.int64)
    gc8 = np.minimum(g8, GPTOSS_LIMIT_Q8)
    c_ghi = sp_grow.col(f"{tag}.ghi", hi, phase=1)
    c_gc8 = sp_grow.col(f"{tag}.gc8", gc8, phase=1)
    _bool(sp_grow, c_ghi, f"{tag}.ghi_bool")
    sp_grow.zero(c_gc8.ex - (c_ghi.ex * Z.Ex.const(GPTOSS_LIMIT_Q8) + (one - c_ghi.ex) * c_gq8.ex), tag=f"{tag}.gc8_eq")
    gsl = np.where(hi == 1, g8 - GPTOSS_LIMIT_Q8, GPTOSS_LIMIT_Q8 - 1 - g8)
    c_gsl = sp_grow.col(f"{tag}.gsl", gsl, phase=1)
    # hi: g8 - L >= 0 ; lo: L - 1 - g8 >= 0  (|g8| < 2^28, so both non-negative slacks fit 42 bits; no bias)
    sp_grow.zero(c_gsl.ex - (c_ghi.ex * (c_gq8.ex - Z.Ex.const(GPTOSS_LIMIT_Q8))
                             + (one - c_ghi.ex) * (Z.Ex.const(GPTOSS_LIMIT_Q8 - 1) - c_gq8.ex)), tag=f"{tag}.gsl_eq")
    LG.range_check_exact_bits(cir, sp_grow, f"{tag}.gsl", c_gsl, gsl, 42)
    a8n = GPTOSS_ALPHA_NUM * gc8 + 512
    c_a8, a8 = _floor_div(cir, sp_grow, f"{tag}.a8", Z.Ex.const(GPTOSS_ALPHA_NUM) * c_gc8.ex + Z.Ex.const(512), a8n, 1024, 42, 1 << 40)
    c_sg2, sg2 = _sig14(cir, sp_grow, f"{tag}.so", c_a8, a8)
    glu8 = (gc8 * sg2) // LG.EXP14_SCALE
    c_glu, _ = _floor_div(cir, sp_grow, f"{tag}.glu", c_gc8.ex * c_sg2.ex, gc8 * sg2, LG.EXP14_SCALE, 42, 1 << 40)
    u8 = uq8.reshape(-1)
    uhi = (u8 > GPTOSS_LIMIT_Q8).astype(np.int64)
    ulo = (u8 < -GPTOSS_LIMIT_Q8).astype(np.int64)
    uc8 = np.clip(u8, -GPTOSS_LIMIT_Q8, GPTOSS_LIMIT_Q8)
    c_uhi = sp_grow.col(f"{tag}.uhi", uhi, phase=1)
    c_ulo = sp_grow.col(f"{tag}.ulo", ulo, phase=1)
    c_uc8 = sp_grow.col(f"{tag}.uc8", uc8, phase=1)
    _bool(sp_grow, c_uhi, f"{tag}.uhi_bool")
    _bool(sp_grow, c_ulo, f"{tag}.ulo_bool")
    sp_grow.zero(c_uhi.ex * c_ulo.ex, tag=f"{tag}.u_excl")
    Lq = Z.Ex.const(GPTOSS_LIMIT_Q8)
    sp_grow.zero(c_uc8.ex - (c_uhi.ex * Lq - c_ulo.ex * Lq + (one - c_uhi.ex - c_ulo.ex) * c_uq8.ex), tag=f"{tag}.uc8_eq")
    usl = np.where(uhi == 1, u8 - GPTOSS_LIMIT_Q8 - 1, np.where(ulo == 1, -GPTOSS_LIMIT_Q8 - 1 - u8, 0))
    usl_mid = np.where((uhi + ulo) == 0, 2 * GPTOSS_LIMIT_Q8 - (u8 + GPTOSS_LIMIT_Q8), 0)
    c_usl = sp_grow.col(f"{tag}.usl", usl, phase=1)
    c_usm = sp_grow.col(f"{tag}.usm", usl_mid, phase=1)
    sp_grow.zero(c_usl.ex - (c_uhi.ex * (c_uq8.ex - Lq - one) + c_ulo.ex * (Z.Ex.const(-GPTOSS_LIMIT_Q8 - 1) - c_uq8.ex)),
                 tag=f"{tag}.usl_eq")
    sp_grow.zero(c_usm.ex - (one - c_uhi.ex - c_ulo.ex) * (Lq - c_uq8.ex), tag=f"{tag}.usm_eq")
    LG.range_check_exact_bits(cir, sp_grow, f"{tag}.usl", c_usl, usl, 42)
    LG.range_check_exact_bits(cir, sp_grow, f"{tag}.usm", c_usm, usl_mid, 13)
    out16 = (uc8 + 256) * glu8
    c_o16 = sp_grow.col(f"{tag}.o16", out16, phase=1)
    sp_grow.zero(c_o16.ex - (c_uc8.ex + Z.Ex.const(256)) * c_glu.ex, tag=f"{tag}.o16_eq")
    _dyadic_pair(cir, tag=f"{tag}.oss", sp_item=sp_sl, sp_row=sp_grow, item_vars_on_row=gsv, e_a=ea_v,
                 e_b=np.full(n_sl, 16 + FMC.SCALE_EXP_BIAS), e_a_ex=c_ea.ex, e_b_ex=Z.Ex.const(16 + FMC.SCALE_EXP_BIAS),
                 c_a=c_asl_g, a_flat=asl_2d.reshape(-1), c_b=c_o16, b_flat=out16, tol_a=96, tol_b=1024,
                 rows_per_item=t_o, gate_col=c_goss, gate_vals=g_oss)

    # ---- zero padding beyond d_ff and canonical exponent of the committed a_j
    LG.add_prefix_zero_pad_check(
        cir, sp_av, tag=f"{tag}.dff_pad", coord_ex=flat_ex, coord_vals_1d=flat_grid, bound_ex_on_vec=dff_av,
        bound_vals_1d=np.repeat(rep(dff_v), kt), max_bits=(skm * kt).bit_length() + 1, zero_cols=[("a", c_a)])
    bnd_v = act * dff_v + (1 - act) * (skm * kt)
    c_bnd = sp_sl.col(f"{tag}.cbnd", bnd_v, phase=1)
    sp_sl.zero(c_bnd.ex - (c_act.ex * S[f"dff_{pref}"].ex + (one - c_act.ex) * Z.Ex.const(skm * kt)), tag=f"{tag}.cbnd_eq")
    LG.add_canonical_dyadic_scale_check(
        cir, tag=f"{tag}.ea_can", n_items=n_sl, sp_slot=sp_sl, sp_vec=sp_av, slot_vmap_on_vec=av_s[cb:],
        ind0_on_vec=Z.Ex.atom(Z.SelLt(sp_av.vars("k") + av_s[:cb], 1)), abs_ex_on_vec=c_a_abs.ex,
        abs_2d=np.abs(a_2d).reshape(n_sl, skm * kt), e_b_1d=ea_v, e_b_ex=c_ea.ex, e_min_b=40, e_max_b=88,
        min_canonical_mag=4096, v_alpha_item=v_asl,
        coord_bounds=[("ff", flat_ex, flat_grid.reshape(n_sl, skm * kt), c_bnd.ex, bnd_v, (skm * kt).bit_length() + 1)],
        c_gate=c_act, gate_1d=act)
    return c_dcen, c_dadot, dcen_it, dadot_it



def _vw_alpha(v, src_vars):
    return Z.Ex.atom(Z.View(v, varmap=_fit(src_vars, v.nbits)))


class _Binders(list):
    pass


class _IOView:
    """Prover-side accessor of the unified trace: State leaves (Quadrant (0, 0)) + slot-indexed FFN intermediates
    (Quadrant (0, 1)) + the engine's FFN records."""

    def __init__(self, env: FTC.FullInferenceEnvelope, trace):
        self.env, self.trace = env, trace
        self.n_layers = int(trace.n_layers)

    def rec(self, t, l):
        return self.trace.moe_rec[(int(t), int(l))]

    def open_a(self, t, l, j, c):
        tr, env = self.trace, self.env
        idx = unified_amlp_leaf_idx(env, self.n_layers, t, l, j, c)
        kt = env.menv.k_tile
        a = tr.uni_a_q[t, l, j, c * kt:(c + 1) * kt].astype(np.int64)
        ea = int(tr.uni_ea_b[t, l, j])
        words = FTC.encode_amlp_leaf_words_batch(
            env, np.array([idx]), np.array([t]), np.array([l]), np.array([c]), a[None, :].astype(np.int16),
            np.array([ea]), env.menv.s_k_max, tr.uni_a_salts[t, l, j, c][None, :], slot_ids=np.array([j]))[0]
        sib, dr = tr.tree.open(idx)
        return {"leaf_idx": idx, "a": a, "ea_b": ea, "words": words, "siblings": sib, "dir_bits": dr}


def _state_words(env, o, n_exec, n_layers):
    return FTC.encode_state_leaf_words_batch(
        env, np.array([o["leaf_idx"]]), np.array([o["t"]]), np.array([o["l"]]),
        o["h_in"][None, :].astype(np.int16), o["h_mid"][None, :].astype(np.int16), o["o_attn"][None, :].astype(np.int16),
        np.array([o["ehin_b"]]), np.array([o["ehmid_b"]]), np.array([o["eo_b"]]), n_exec, n_layers,
        o["salt"][None, :])[0].reshape(env.n_state_blocks, 8)


def derive_unified_ffn_draws(env: FTC.FullInferenceEnvelope, mc: FMC.MoEModelCommitment, spot_seed_fp4, tok_bounds,
                             B=None) -> tuple[list[dict], np.ndarray]:
    """Exact prover-side replica of the in-circuit stratified `DRAW_DOM_MLP` draws."""
    m = env.m_mlp
    t_o = env.menv.t_o
    nl = int(mc.cfg_vals["n_layers"])
    ss4 = np.array(spot_seed_fp4, dtype=np.uint64)
    items, modn = [], np.ones(N_DRAWS_PER_ITEM * m, dtype=np.int64)
    for s in range(m):
        is_dec = 1 if s >= m // 2 else 0
        b_ = s * N_DRAWS_PER_ITEM
        w = [int(P2M.derive_spot_draw(ss4, b_ + j, domain=FTC.DRAW_DOM_MLP, B=B)[0]) for j in range(5)]
        mn_t = tok_bounds["decode_cnt"] if is_dec else tok_bounds["prefill_cnt"]
        slo_t = w[0] % mn_t
        l = w[1] % nl
        lm = mc.layer_meta[l]
        modn[b_:b_ + 5] = (mn_t, nl, lm["nff_e"] if lm["is_moe"] else 1, lm["nff_s"] if lm["has_shared"] else 1,
                           mc.cfg_vals["d_model"] // t_o)
        items.append({"t": is_dec * tok_bounds["decode_start"] + slo_t, "slo_t": slo_t, "l": l,
                      "rffe": w[2] % int(modn[b_ + 2]), "rffs": w[3] % int(modn[b_ + 3]), "rd": w[4] % int(modn[b_ + 4]),
                      "is_dec": is_dec})
    return items, modn


def compile_unified_moe_sublayer(ctx: G.Ctx, cir: Z.Circuit, *, env: FTC.FullInferenceEnvelope, stmt, mc, trace,
                                 pub_model_id, pub_trace_root, pub_spot_seed, cfg_cols, tok_bounds, v_pw_blk, v_pw_lane,
                                 ch_gemm, ch_lane, p2_B, claim_override: dict | None = None):
    """Compile `sp_ffn_sub` into `cir`.  Returns the Phase-10 filler `fill(r_gemm, pw_blk_arr, pw_lane_arr)`.
    `claim_override` (white-box forgery hook): {(t, l): [expert ids claimed for slots 0..k-1]}."""
    check_unified_envelope(env)
    menv = env.menv
    uenv = _UEnv(menv=menv, m_moe=env.m_mlp, trace_tree_depth=env.trace_tree_depth, max_layers=env.max_layers)
    io = _IOView(env, trace)
    kt, t_o = menv.k_tile, menv.t_o
    kb = (kt - 1).bit_length()
    ob = (t_o - 1).bit_length()
    m = env.m_mlp
    n_vw = uenv.n_vw
    EP = FMC.MOE_E_PAD
    one = Z.Ex.const(1)
    if menv.weight_tree_depth != mc.menv.weight_tree_depth or mc.max_layers != env.max_layers:
        raise ValueError("commitment / envelope mismatch (weight_tree_depth, max_layers)")
    alph = _Alphas(cir, ch_gemm)
    binders = _Binders()
    binders.v_pw_blk, binders.v_pw_lane, binders.ch_lane = v_pw_blk, v_pw_lane, ch_lane
    nl = io.n_layers
    n_exec = int(tok_bounds["n_exec"])

    # ------------------------------------------------------------------ item space, cfg scalars, draws
    sb = LG.safe_bits(m, min_bits=6)
    sp_m = ctx.space("ffn.item", [("s", sb)], padded=False, content=m)
    s_vars = sp_m.vars("s")
    it_cols = {}

    def _icol(nm, vals):
        c = sp_m.col(nm, np.asarray(vals, dtype=np.int64), phase=1)
        it_cols[nm] = c
        return c

    c_nl = _icol("nl", [nl] * m)
    c_dm = _icol("dm", [mc.cfg_vals["d_model"]] * m)
    c_nbase = _icol("nbase", [mc.geom.norm_base] * m)
    for col, (blk, lane), tg in ((c_nl, (0, 0), "nl"), (c_dm, (0, 1), "dm"), (c_nbase, (2, 2), "nbase")):
        LG.bind_scalar_from_space(cir, dst_sp=sp_m, dst_col=col, src_vec=cfg_cols[lane].vec, src_offset=blk,
                                  tag=f"ffn.cfg_{tg}")
    tb_vals = {k: tok_bounds[k] for k in ("prefill_cnt", "decode_start", "decode_cnt", "n_exec")}
    c_pref = _icol("pref_cnt", [tb_vals["prefill_cnt"]] * m)
    c_dst = _icol("dec_st", [tb_vals["decode_start"]] * m)
    c_dcnt = _icol("dec_cnt", [tb_vals["decode_cnt"]] * m)
    c_nexec = _icol("nexec", [n_exec] * m)
    for col, key in ((c_pref, "c_pref_cnt"), (c_dst, "c_dec_st"), (c_dcnt, "c_dec_cnt"), (c_nexec, "c_nexec")):
        LG.bind_scalar_from_space(cir, dst_sp=sp_m, dst_col=col, src_vec=tok_bounds[key].vec, src_offset=0,
                                  tag=f"ffn.{key}")
    items, modn = derive_unified_ffn_draws(env, mc, stmt.spot_seed_fp4(), tb_vals, B=p2_B)
    n_dr = N_DRAWS_PER_ITEM * m
    sp_drw, c_d_slo, c_d_modn = LG.add_seed_mod_draws(
        ctx, name="ffn.drw", n_draws=n_dr, spot_seed_pub_atoms=pub_spot_seed,
        spot_seed_vals=np.array(stmt.spot_seed_fp4(), dtype=np.uint64), mod_n_1d=modn, domain_draw=FTC.DRAW_DOM_MLP,
        min_s_bits=sb + 3, B=p2_B)
    dr_hi = sp_drw.axes[0][1] - 3

    def _drw(col, j):
        return Z.Ex.atom(Z.View(col.vec, varmap=[("const", 0)] * 2 + [("const", (j >> b) & 1) for b in range(3)]
                                + _fit(s_vars, dr_hi)))

    c_isdec = _icol("is_dec", [x["is_dec"] for x in items])
    sp_m.zero(c_isdec.ex - (one - sp_m.lt("s", m // 2)), tag="ffn.is_dec_eq")
    c_t = _icol("t", [x["t"] for x in items])
    c_l = _icol("l", [x["l"] for x in items])
    c_rffe = _icol("rff_e", [x["rffe"] for x in items])
    c_rffs = _icol("rff_s", [x["rffs"] for x in items])
    c_rd = _icol("rd", [x["rd"] for x in items])

    # ------------------------------------------------------------------ private layer descriptor DOM_MOE_LAYER[l]
    lay_w = np.stack([mc.layer_leaf_words(x["l"]).reshape(FMC.MOE_N_LAYER_BLOCKS, 8) for x in items])
    lay_o = [mc.tree.open(mc.lmeta_base + x["l"]) for x in items]
    sp_ly, _, c_ly_msg, _, c_ly_iacc, ly_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "ffn.p2lay", n_items=m, n_sponge_blocks=FMC.MOE_N_LAYER_BLOCKS, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=lay_w, siblings_3d=np.stack([o[0] for o in lay_o]),
        dir_bits_2d=np.stack([o[1] for o in lay_o]), domain_sponge=FMC.DOM_MOE_LAYER, min_s_bits=sb, B=p2_B)
    lmeta_base = menv.cfg_leaf_idx - env.max_layers
    sp_m.zero(_hdr(c_ly_iacc, sp_ly, ly_ml, s_vars) - (Z.Ex.const(lmeta_base) + c_l.ex), tag="ffn.lay_iacc")
    LM = [mc.layer_meta[x["l"]] for x in items]

    def _lf(nm):
        blk, lane = FMC.MOE_LAYER_FIELD_POS[nm]
        return _hdr(c_ly_msg[lane], sp_ly, blk, s_vars)

    sp_m.zero(_lf("leaf_idx") - (Z.Ex.const(lmeta_base) + c_l.ex), tag="ffn.lay_h0")
    sp_m.zero(_lf("layer") - c_l.ex, tag="ffn.lay_l")
    sp_m.zero(_lf("post_norm_leaf") - (c_nbase.ex + Z.Ex.const(2) * c_l.ex + one), tag="ffn.lay_pnorm")
    fld = {}
    for nm in ("l_base", "is_moe", "n_experts", "top_k", "route_fn", "norm_set", "rsf_q14", "act_kind", "use_cbias",
               "has_bias", "router_off", "rbias_off", "eoff", "tpe", "nff_e", "sk_e", "d_ffe", "soff", "nff_s",
               "sk_s", "d_ffs", "has_shared"):
        fld[nm] = c = sp_m.col(f"f_{nm}", [x[nm] for x in LM], phase=1)
        sp_m.zero(c.ex - _lf(nm), tag=f"ffn.f_{nm}")
    for nm in ("is_moe", "route_fn", "act_kind", "use_cbias", "has_bias", "has_shared"):
        _bool(sp_m, fld[nm], f"ffn.f_{nm}_bool")
    it_cols.update({"lbase": fld["l_base"], "boff_e": fld["eoff"], "boff_s": fld["soff"], "tpe_e": fld["tpe"],
                    "nff_e": fld["nff_e"], "nff_s": fld["nff_s"], "sk_e": fld["sk_e"], "sk_s": fld["sk_s"],
                    "dff_e": fld["d_ffe"], "dff_s": fld["d_ffs"], "hb": fld["has_bias"], "ak": fld["act_kind"]})
    c_tpe0 = _icol("tpe_s", [0] * m)
    sp_m.zero(c_tpe0.ex, tag="ffn.tpe_s0")
    ism, hsh = fld["is_moe"].ex, fld["has_shared"].ex
    # authenticated draw moduli (stratified prefill / decode pools, ZERO public n_tok)
    sp_m.zero(_drw(c_d_modn, 0) - ((one - c_isdec.ex) * c_pref.ex + c_isdec.ex * c_dcnt.ex), tag="ffn.mn_t")
    sp_m.zero(_drw(c_d_modn, 1) - c_nl.ex, tag="ffn.mn_l")
    sp_m.zero(Z.Ex.const(t_o) * _drw(c_d_modn, 2) - (fld["d_ffe"].ex + (one - ism) * Z.Ex.const(t_o)), tag="ffn.mn_rffe")
    sp_m.zero(Z.Ex.const(t_o) * _drw(c_d_modn, 3) - (fld["d_ffs"].ex + (one - hsh) * Z.Ex.const(t_o)), tag="ffn.mn_rffs")
    sp_m.zero(Z.Ex.const(t_o) * _drw(c_d_modn, 4) - c_dm.ex, tag="ffn.mn_rd")
    for j in range(5, N_DRAWS_PER_ITEM):
        sp_m.zero(_drw(c_d_modn, j) - one, tag=f"ffn.mn_unused{j}")
    sp_m.zero(c_t.ex - (c_isdec.ex * c_dst.ex + _drw(c_d_slo, 0)), tag="ffn.draw0_eq")
    for j, col in ((1, c_l), (2, c_rffe), (3, c_rffs), (4, c_rd)):
        sp_m.zero(col.ex - _drw(c_d_slo, j), tag=f"ffn.draw{j}_eq")
    sp_m.zero(Z.Ex.const(t_o) * fld["nff_e"].ex - fld["d_ffe"].ex, tag="ffn.nff_e")
    sp_m.zero(Z.Ex.const(t_o) * fld["nff_s"].ex - fld["d_ffs"].ex, tag="ffn.nff_s")

    # ------------------------------------------------------------------ State(t, l), State(t, l + 1), post-norm leaf
    stc_o = [trace.open_state(x["t"], x["l"]) for x in items]
    stn_o = [trace.open_state(x["t"], x["l"] + 1) for x in items]
    nrm_o = [mc.open_norm(2 * x["l"] + 1) for x in items]
    stc_w = np.stack([_state_words(env, o, n_exec, nl) for o in stc_o])
    stn_w = np.stack([_state_words(env, o, n_exec, nl) for o in stn_o])
    nrm_w = np.stack([mc.norm_leaf_words(2 * x["l"] + 1).reshape(menv.n_norm_blocks, 8) for x in items])
    regs = {}
    for nm, w3, opens, dom, depth, root, ftb in (
        ("stc", stc_w, stc_o, FTC.DOM_TR_STATE, env.trace_tree_depth, pub_trace_root, (0, 0)),
        ("stn", stn_w, stn_o, FTC.DOM_TR_STATE, env.trace_tree_depth, pub_trace_root, (0, 0)),
        ("nrm", nrm_w, nrm_o, FMC.DOM_NORM, menv.weight_tree_depth, pub_model_id, ()),
    ):
        kw = {"fixed_top_bits": ftb} if ftb else {}
        regs[nm] = P2M.add_sponge_merkle_openings_region(
            ctx, f"ffn.p2{nm}", n_items=m, n_sponge_blocks=w3.shape[1], tree_depth=depth, root_pub_atoms=root,
            msg_words_3d=w3, siblings_3d=np.stack([o["siblings"] for o in opens]),
            dir_bits_2d=np.stack([o["dir_bits"] for o in opens]), domain_sponge=dom, min_s_bits=sb, B=p2_B, **kw)
    sp_stc, _, c_stc, _, c_stc_i, stc_ml = regs["stc"]
    sp_stn, _, c_stn, _, c_stn_i, stn_ml = regs["stn"]
    sp_nrm, _, c_nrm, _, c_nrm_i, nrm_ml = regs["nrm"]
    shr = 3 * n_vw
    nrm_hdr = n_vw + (menv.n_qk_words // 8)
    exp_stc = c_t.ex * (c_nl.ex + one) + c_l.ex
    exp_nrm = c_nbase.ex + Z.Ex.const(2) * c_l.ex + one
    for nm, ex in (("stc_iacc", _hdr(c_stc_i, sp_stc, stc_ml, s_vars) - exp_stc),
                   ("stc_h0", _hdr(c_stc[0], sp_stc, shr, s_vars) - exp_stc),
                   ("stc_t", _hdr(c_stc[1], sp_stc, shr, s_vars) - c_t.ex),
                   ("stc_l", _hdr(c_stc[2], sp_stc, shr, s_vars) - c_l.ex),
                   ("stc_nexec", _hdr(c_stc[6], sp_stc, shr, s_vars) - c_nexec.ex),
                   ("stc_nl", _hdr(c_stc[7], sp_stc, shr, s_vars) - c_nl.ex),
                   ("stn_iacc", _hdr(c_stn_i, sp_stn, stn_ml, s_vars) - (exp_stc + one)),
                   ("stn_h0", _hdr(c_stn[0], sp_stn, shr, s_vars) - (exp_stc + one)),
                   ("stn_t", _hdr(c_stn[1], sp_stn, shr, s_vars) - c_t.ex),
                   ("stn_l", _hdr(c_stn[2], sp_stn, shr, s_vars) - (c_l.ex + one)),
                   ("nrm_iacc", _hdr(c_nrm_i, sp_nrm, nrm_ml, s_vars) - exp_nrm),
                   ("nrm_h0", _hdr(c_nrm[0], sp_nrm, nrm_hdr, s_vars) - exp_nrm),
                   ("nrm_l", _hdr(c_nrm[1], sp_nrm, nrm_hdr, s_vars) - c_l.ex),
                   ("nrm_kind1", _hdr(c_nrm[2], sp_nrm, nrm_hdr, s_vars) - one)):
        sp_m.zero(ex, tag=f"ffn.{nm}")
    ex_v = np.array([o["e_x_biased"] for o in nrm_o], dtype=np.int64)
    ehm_v = np.array([o["ehmid_b"] for o in stc_o], dtype=np.int64)
    ehn_v = np.array([o["ehin_b"] for o in stn_o], dtype=np.int64)
    c_ex = _icol("ex_b", ex_v)
    it_cols["ex_b_vals"] = ex_v
    sp_m.zero(c_ex.ex - _hdr(c_nrm[3], sp_nrm, nrm_hdr, s_vars), tag="ffn.ex_norm")
    e_hm_ex = _hdr(c_stc[4], sp_stc, shr, s_vars)
    e_hn_ex = _hdr(c_stn[3], sp_stn, shr, s_vars)

    ib = max(1, (m - 1).bit_length())
    sb_mv = LG.safe_grid_s_bits(m, kt, min_s_bits=ib)
    sp_mv = ctx.space("ffn.vec", [("s", sb_mv), ("k", kb)], padded=False, content=m * kt)
    hm_2d = np.stack([o["h_mid"] for o in stc_o]).astype(np.int64)
    hn_2d = np.stack([o["h_in"] for o in stn_o]).astype(np.int64)
    gam_2d = np.stack([o["gamma_main"] for o in nrm_o]).astype(np.int64)
    x_2d = np.stack([trace.x_mlp_i16[x["t"], x["l"]] for x in items]).astype(np.int64)
    c_x, _, c_xabs = LG.add_signed_i14_col(cir, sp_mv, "x", x_2d.reshape(-1), max_abs_bits=13)
    c_hm, _, c_hmabs = LG.add_signed_i14_col(cir, sp_mv, "hmid", hm_2d.reshape(-1), max_abs_bits=13)
    c_hn, _, c_hnabs = LG.add_signed_i14_col(cir, sp_mv, "hnxt", hn_2d.reshape(-1), max_abs_bits=13)
    c_gam, _, _ = LG.add_signed_i14_col(cir, sp_mv, "gam", gam_2d.reshape(-1))
    v_am = alph.new("ffn.alpha_s", m, nbits=max(sb, sp_stc.axes[0][1], sp_nrm.axes[0][1],
                                                LG.safe_grid_s_bits(m, kt // t_o, min_s_bits=sb)))
    LG.add_positive_rmsnorm_check(cir, tag="ffn.rms", n_items=m, sp_slot=sp_m, sp_vec=sp_mv, c_hraw=c_hm, hraw_2d=hm_2d,
                                  c_gamma=c_gam, gamma_2d=gam_2d, c_xout=c_x, xout_2d=x_2d, v_alpha_item=v_am)
    for nm, cv, spr, cm, w3, off in (("hm", c_hm, sp_stc, c_stc, stc_w, n_vw), ("hn", c_hn, sp_stn, c_stn, stn_w, 0),
                                     ("gam", c_gam, sp_nrm, c_nrm, nrm_w, 0)):
        binders.append(LG.bind_packed_i15_to_sponge(
            cir, tag=f"ffn.rlc_{nm}", n_items=m, sp_vec=sp_mv, c_val=cv, sp_p2=spr, c_p2_msg=cm, r_blk_offset=off,
            n_blk=n_vw, v_alpha_item=v_am, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
            p2_msgs_slice_3d=w3[:, off:off + n_vw, :]))
    mv_k = Z.Ex.atom(Z.IndexP(sp_mv.vars("k"), 1))
    k_grid = np.tile(np.arange(kt, dtype=np.int64), m)
    dm_on_v = _vw(c_dm, sp_mv.vars("s"))
    dm_rep = np.full(m * kt, mc.cfg_vals["d_model"], dtype=np.int64)
    LG.add_prefix_zero_pad_check(cir, sp_mv, tag="ffn.dm_pad", coord_ex=mv_k, coord_vals_1d=k_grid,
                                 bound_ex_on_vec=dm_on_v, bound_vals_1d=dm_rep, max_bits=max(13, kb + 1),
                                 zero_cols=[("x", c_x), ("hm", c_hm), ("hn", c_hn)])
    dm_m = np.full(m, mc.cfg_vals["d_model"], dtype=np.int64)
    for nm, cabs, arr, ev, eex in (("ehm", c_hmabs, hm_2d, ehm_v, e_hm_ex), ("ehn", c_hnabs, hn_2d, ehn_v, e_hn_ex)):
        LG.add_canonical_dyadic_scale_check(
            cir, tag=f"ffn.{nm}_can", n_items=m, sp_slot=sp_m, sp_vec=sp_mv, slot_vmap_on_vec=sp_mv.vars("s"),
            ind0_on_vec=sp_mv.ind(k=0), abs_ex_on_vec=cabs.ex, abs_2d=np.abs(arr), e_b_1d=ev, e_b_ex=eex,
            e_min_b=40, e_max_b=88, min_canonical_mag=4096, v_alpha_item=v_am,
            coord_bounds=[("k", mv_k, k_grid.reshape(m, kt), c_dm.ex, dm_m, max(12, kb))])

    # engine FFN records at the drawn coordinates (honest or SELF-CONSISTENTLY cheated engine)
    REC = [io.rec(x["t"], x["l"]) for x in items]

    # x_aug = x + [k == d_model] * has_bias * 2^{ex - 64}
    hb_v = np.array([x["has_bias"] for x in LM], dtype=np.int64)
    dlt = hb_v * (ex_v - FMC.SCALE_EXP_BIAS)
    c_dlt = _icol("dltx", dlt)
    sp_m.zero(c_dlt.ex - fld["has_bias"].ex * (c_ex.ex - Z.Ex.const(FMC.SCALE_EXP_BIAS)), tag="moe.dltx_eq")
    pwx, c_pwx = LG.add_pow2_u5_col(sp_m, "moe.pwx", dlt, c_dlt.ex)
    onex = hb_v * pwx
    c_onex = _icol("onex", onex)
    sp_m.zero(c_onex.ex - fld["has_bias"].ex * c_pwx.ex, tag="moe.onex_eq")
    isbx = ((k_grid == mc.cfg_vals["d_model"]) & (np.repeat(hb_v, kt) == 1)).astype(np.int64)
    c_isbx = sp_mv.col("isbx", isbx, phase=1)
    _bool(sp_mv, c_isbx, "moe.isbx_bool")
    sp_mv.zero(c_isbx.ex * (mv_k - dm_on_v), tag="moe.isbx_pos")
    cir.sumzero(sp_mv.nv, sp_mv.sel() * _vw_alpha(v_am, sp_mv.vars("s")) * (
        c_isbx.ex - sp_mv.ind(k=0) * _vw(fld["has_bias"], sp_mv.vars("s"))), eq_vars=(), tag="moe.isbx_sum")
    xaug_2d = x_2d + (isbx * np.repeat(onex, kt)).reshape(m, kt)
    xaug_abs = np.abs(x_2d.reshape(-1)) + isbx * np.repeat(onex, kt)
    # Disjoint supports (`x = 0` for `k >= d_model`, `isbx = 1` only at `k == d_model`, `onex >= 0`) -> exact `|x_aug|`.
    c_xaug = sp_mv.col("xaug", xaug_2d.reshape(-1), phase=1)
    c_xaug_abs = sp_mv.col("xaug.abs", xaug_abs, phase=1)
    sp_mv.zero(c_xaug.ex - (c_x.ex + c_isbx.ex * _vw(c_onex, sp_mv.vars("s"))), tag="moe.xaug_eq")
    sp_mv.zero(c_xaug_abs.ex - (c_xabs.ex + c_isbx.ex * _vw(c_onex, sp_mv.vars("s"))), tag="moe.xaug_abs_eq")

    # ------------------------------------------------------------------ router GEMM over ALL 128 rows
    nrt = uenv.n_router_tiles
    rtb = (nrt - 1).bit_length()
    n_ri = m * nrt
    ib = max(1, (m - 1).bit_length())                   # item-index bits (tight: minimises every grid space)
    rb_bits = max(LG.safe_bits(n_ri, min_bits=1), rtb + ib)
    r_open = [mc.open_tile(LM[s]["l_base"] + LM[s]["router_off"] + r) for s in range(m) for r in range(nrt)]
    r_msgs = np.stack([mc.tile_words(o["leaf_idx"]) for o in r_open]).reshape(n_ri, menv.n_w_blocks, 8)
    sp_pr, _, cr_msg, _, cr_iacc, r_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "moe.p2r", n_items=n_ri, n_sponge_blocks=menv.n_w_blocks, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=r_msgs, siblings_3d=np.stack([o["siblings"] for o in r_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in r_open]), domain_sponge=FMC.DOM_W_TILE, min_s_bits=rb_bits,
        B=p2_B)
    sp_ri = ctx.space("moe.ri", [("s", rb_bits)], padded=False, content=n_ri)
    rv = sp_ri.vars("s")
    rt_ex = Z.Ex.atom(Z.IndexP(rv[:rtb], 1))
    ewr_v = np.array([r_open[s * nrt]["ew_biased"] for s in range(m)], dtype=np.int64)
    c_ewr = _icol("ewr", ewr_v)
    r_idx_ex = _vw(fld["l_base"], rv[rtb:]) + _vw(fld["router_off"], rv[rtb:]) + rt_ex
    W_hdr = menv.n_w_data_blocks
    for nm, ex in (("iacc", _hdr(cr_iacc, sp_pr, r_ml, rv) - r_idx_ex), ("h0", _hdr(cr_msg[0], sp_pr, W_hdr, rv) - r_idx_ex),
                   ("op", _hdr(cr_msg[1], sp_pr, W_hdr, rv) - Z.Ex.const(FMC.OP_ROUTER)),
                   ("l", _hdr(cr_msg[2], sp_pr, W_hdr, rv) - _vw(c_l, rv[rtb:])),
                   ("rs", _hdr(cr_msg[3], sp_pr, W_hdr, rv) - rt_ex), ("kc", _hdr(cr_msg[4], sp_pr, W_hdr, rv)),
                   ("ew", _hdr(cr_msg[5], sp_pr, W_hdr, rv) - _vw(c_ewr, rv[rtb:])),
                   ("exp", _hdr(cr_msg[4], sp_pr, W_hdr + 1, rv))):
        sp_ri.zero(ex, tag=f"moe.r_{nm}")
    sp_rx = ctx.space("moe.rx", [("s", rb_bits), ("k", kb)], padded=False, content=n_ri * kt)
    rx_2d = np.repeat(xaug_2d, nrt, axis=0)
    c_rx, _, c_rxabs = LG.add_signed_i14_col(cir, sp_rx, "rx", rx_2d.reshape(-1))
    sp_rx.zero(c_rx.ex - _vw(c_xaug, sp_rx.vars("k") + sp_rx.vars("s")[rtb:]), tag="moe.rx_eq")
    wr_3d = np.stack([o["w_tile"] for o in r_open])
    ey_r = ewr_v + ex_v - FMC.SCALE_EXP_BIAS - 10
    robs = np.zeros((m, EP), dtype=np.int64)
    for s, x in enumerate(items):
        robs[s] = REC[s]["router_y_obs"]
    v_arr = alph.new("moe.arr", m * EP, nbits=ob + LG.safe_grid_s_bits(n_ri, t_o * kt, min_s_bits=rb_bits))
    sp_rmac, sp_e, c_wr, c_robs, _, _, _, _ = LG.add_gemm_tiles_check(
        ctx, cir, name="moe.router", n_items=n_ri, t_o=t_o, k_tile=kt, w_tiles_3d=wr_3d, sp_x=sp_rx, c_x=c_rx,
        c_xabs=c_rxabs, x_2d=rx_2d, y_obs_2d=robs.reshape(n_ri, t_o), v_alpha_row=v_arr)
    v_ar = alph.new("moe.ar", n_ri, nbits=max(sp_pr.axes[0][1], sp_rmac.axes[0][1]))
    binders.append(LG.bind_packed_i15_to_sponge(
        cir, tag="moe.rlc_wr", n_items=n_ri, sp_vec=_FlatMac(sp_rmac), c_val=c_wr, sp_p2=sp_pr, c_p2_msg=cr_msg,
        r_blk_offset=0, n_blk=menv.n_w_data_blocks, v_alpha_item=v_ar, v_pw_blk=binders.v_pw_blk,
        v_pw_lane=binders.v_pw_lane, ch_lane=ch_lane, p2_msgs_slice_3d=r_msgs[:, :menv.n_w_data_blocks, :]))

    # router-correction-bias tile (one per item), unpacked on (item, o, k)
    cb_open = [mc.open_tile(LM[s]["l_base"] + LM[s]["rbias_off"]) for s in range(m)]
    cb_msgs = np.stack([mc.tile_words(o["leaf_idx"]) for o in cb_open]).reshape(m, menv.n_w_blocks, 8)
    sb_cb = LG.safe_grid_s_bits(m, t_o * kt, min_s_bits=ib)
    sp_pcb, _, ccb_msg, _, ccb_iacc, cb_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "moe.p2cb", n_items=m, n_sponge_blocks=menv.n_w_blocks, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=cb_msgs, siblings_3d=np.stack([o["siblings"] for o in cb_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in cb_open]), domain_sponge=FMC.DOM_W_TILE, min_s_bits=sb_cb, B=p2_B)
    cb_idx_ex = fld["l_base"].ex + fld["rbias_off"].ex
    for nm, ex in (("iacc", _hdr(ccb_iacc, sp_pcb, cb_ml, s_vars) - cb_idx_ex),
                   ("h0", _hdr(ccb_msg[0], sp_pcb, W_hdr, s_vars) - cb_idx_ex),
                   ("op", _hdr(ccb_msg[1], sp_pcb, W_hdr, s_vars) - Z.Ex.const(FMC.OP_RBIAS)),
                   ("l", _hdr(ccb_msg[2], sp_pcb, W_hdr, s_vars) - c_l.ex)):
        sp_m.zero(ex, tag=f"moe.cb_{nm}")
    sp_cb = ctx.space("moe.cbv", [("s", sb_cb), ("o", ob), ("k", kb)], padded=False, content=m * t_o * kt)
    cbt = np.stack([o["w_tile"] for o in cb_open]).astype(np.int64)
    c_cbv, _, _ = LG.add_signed_i14_col(cir, sp_cb, "cbv", cbt.reshape(-1))
    v_acb = alph.new("moe.acb", m, nbits=max(sp_pcb.axes[0][1], sb_cb))
    binders.append(LG.bind_packed_i15_to_sponge(
        cir, tag="moe.rlc_cb", n_items=m, sp_vec=_FlatMac(sp_cb), c_val=c_cbv, sp_p2=sp_pcb, c_p2_msg=ccb_msg,
        r_blk_offset=0, n_blk=menv.n_w_data_blocks, v_alpha_item=v_acb, v_pw_blk=binders.v_pw_blk,
        v_pw_lane=binders.v_pw_lane, ch_lane=ch_lane, p2_msgs_slice_3d=cb_msgs[:, :menv.n_w_data_blocks, :]))

    # ------------------------------------------------------------------ certified top-k on (item, e)
    ev = sp_e.vars("o") + sp_e.vars("s")[:rtb]
    iv_e = sp_e.vars("s")[rtb:]
    e_ex = Z.Ex.atom(Z.IndexP(ev, 1))
    n_e = m * EP
    e_grid = np.tile(np.arange(EP, dtype=np.int64), m)
    RT = []
    claim = claim_override or {}
    for s, x in enumerate(items):
        rec = REC[s]
        meta = LM[s]
        cbq = cb_open[s]["w_tile"].reshape(-1)[:EP]
        rt = route_ints(meta, robs[s], int(ey_r[s]), cbq, int(cb_open[s]["ew_biased"]))
        ids = list(claim.get((x["t"], x["l"]), [rec["slots"][j]["expert"] for j in range(FMC.MOE_TOPK_MAX)
                                                 if j in rec["slots"]]))
        # pad claimed ids with the true ranking (forgers must still present exactly top_k distinct experts)
        for e in rt["ids"]:
            if len(ids) >= meta["top_k"]:
                break
            if e not in ids:
                ids.append(e)
        ids = ids[:meta["top_k"]]
        b = np.zeros(EP, dtype=np.int64)
        b[ids] = 1
        # weights of the CLAIMED set (exact circuit semantics)
        ns = meta["norm_set"]
        N = rt["valid"] * (b if ns == FMC.NORM_TOPK else (1 if ns == FMC.NORM_ALL else 0))
        s_ref = int(max(rt["s8"][e] for e in ids)) if ids else 0
        dxu = N * (s_ref - rt["s8"])
        esf = LG.EXP14_TABLE[np.clip(dxu, 0, LG.EXP14_LEN - 1)].astype(np.int64)
        fsel = (1 - meta["route_fn"]) * esf + meta["route_fn"] * rt["sig"]
        D = int(np.sum(N * fsel)) + (LG.EXP14_SCALE if ns == FMC.NORM_NONE else 0)
        num = b * fsel * meta["rsf_q14"]
        w = (num + D // 2) // D
        tau = int(min(rt["sel"][e] for e in ids)) if ids else 0
        RT.append(dict(rt, ids=ids, b=b, N=N, s_ref=s_ref, dxu=dxu, esf=esf, fsel=fsel, D=D, num=num, w=w, tau=tau))
    cat = lambda k: np.concatenate([r[k] for r in RT]).astype(np.int64)  # noqa: E731
    valid = cat("valid")
    b_all = cat("b")
    # valid_e == [e < E]
    c_valid = sp_e.col("moe.valid", valid, phase=1)
    _bool(sp_e, c_valid, "moe.valid_bool")
    E_e = _vw(fld["n_experts"], iv_e)
    E_rep = np.repeat([x["n_experts"] for x in LM], EP)
    _bidir_lt(cir, sp_e, "moe.valid", c_valid, valid, e_ex, e_grid, E_e, E_rep, 8)
    c_b = sp_e.col("moe.b", b_all, phase=1)
    _bool(sp_e, c_b, "moe.b_bool")
    sp_e.zero(c_b.ex * (one - c_valid.ex), tag="moe.b_valid")
    first_e = Z.Ex.atom(Z.SelLt(ev, 1))
    v_ai = alph.new("moe.ai", m)
    ai_e = _vw_alpha(v_ai, iv_e)

    def _isum(tag, row_ex, item_ex):
        cir.sumzero(sp_e.nv, sp_e.sel() * ai_e * (row_ex - first_e * item_ex), eq_vars=(), tag=tag)

    _isum("moe.b_sum", c_b.ex, _vw(fld["top_k"], iv_e))
    # Q8 scores and sigmoid
    s8 = cat("s8")
    c_s8 = sp_e.col("moe.s8", s8, phase=1)
    _dyadic_pair(cir, tag="moe.s8", sp_item=sp_m, sp_row=sp_e, item_vars_on_row=iv_e, e_a=np.full(m, 72), e_b=ey_r,
                 e_a_ex=Z.Ex.const(72), e_b_ex=c_ewr.ex + c_ex.ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10), c_a=c_s8,
                 a_flat=s8, c_b=c_robs, b_flat=robs.reshape(-1), tol_a=1, tol_b=1, rows_per_item=EP)
    c_sig, sig = _sig14(cir, sp_e, "moe.rsig", c_s8, s8)
    # correction-bias view and selection score
    ecb_v = np.array([o["ew_biased"] for o in cb_open], dtype=np.int64)
    c_ecb = _icol("ecb", ecb_v)
    sp_m.zero(c_ecb.ex - _hdr(ccb_msg[5], sp_pcb, W_hdr, s_vars), tag="moe.ecb_eq")
    da = np.maximum(78, ecb_v) - 78
    db = np.maximum(78, ecb_v) - ecb_v
    c_cda, c_cdb = _icol("cda", da), _icol("cdb", db)
    sp_m.zero(c_cda.ex * c_cdb.ex, tag="moe.cd_min0")
    sp_m.zero((c_cda.ex - c_cdb.ex) - (c_ecb.ex - Z.Ex.const(78)), tag="moe.cd_eq")
    msig, c_msig = LG.add_pow2_u5_col(sp_m, "moe.msig", da, c_cda.ex)
    mcb, c_mcb = LG.add_pow2_u5_col(sp_m, "moe.mcb", db, c_cdb.ex)
    cbq_all = np.concatenate([o["w_tile"].reshape(-1)[:EP] for o in cb_open]).astype(np.int64)
    c_cbe = sp_e.col("moe.cbe", cbq_all, phase=1)
    cb_k = _fit(ev, kb)
    cb_o = _fit(ev[kb:], ob)
    sp_e.zero(c_cbe.ex - Z.Ex.atom(Z.View(c_cbv.vec, varmap=_fit(cb_k + cb_o + _fit(iv_e, sb), c_cbv.vec.nbits))),
              tag="moe.cbe_eq")
    sel = cat("sel")
    c_sel = sp_e.col("moe.sel", sel, phase=1)
    u_e = _vw(fld["use_cbias"], iv_e)
    sp_e.zero(c_sel.ex - ((one - u_e) * c_robs.ex + u_e * (_vw(c_msig, iv_e) * c_sig.ex + _vw(c_mcb, iv_e) * c_cbe.ex)),
              tag="moe.sel_eq")
    # separating threshold tau attained by an active expert
    tau_v = np.array([r["tau"] for r in RT], dtype=np.int64)
    c_tau = _icol("tau", tau_v)
    sp_m.zero((one - ism) * c_tau.ex, tag="moe.tau_dense0")
    tau_rep = np.repeat(tau_v, EP)
    dom = valid * (b_all * (sel - tau_rep) + (1 - b_all) * (tau_rep - sel))
    if not Z.FORCE and int(dom.min()) < 0:
        raise Z.ProofError(f"moe.dom: top-k dominance violated (min={int(dom.min())})")
    # NON-NEGATIVE slack (no bias!): a negative dominance margin wraps mod p and fails the 48-bit range check
    c_dom = sp_e.col("moe.dom", dom, phase=1)
    tau_e = _vw(c_tau, iv_e)
    sp_e.zero(c_dom.ex - c_valid.ex * (c_b.ex * (c_sel.ex - tau_e) + (one - c_b.ex) * (tau_e - c_sel.ex)),
              tag="moe.dom_eq")
    LG.range_check_exact_bits(cir, sp_e, "moe.dom", c_dom, dom, 48)
    istau = np.zeros(n_e, dtype=np.int64)
    isref = np.zeros(n_e, dtype=np.int64)
    for s, r in enumerate(RT):
        if r["ids"]:
            istau[s * EP + min(r["ids"], key=lambda e: (int(r["sel"][e]), e))] = 1
            isref[s * EP + max(r["ids"], key=lambda e: (int(r["s8"][e]), -e))] = 1
    c_istau = sp_e.col("moe.istau", istau, phase=1)
    c_isref = sp_e.col("moe.isref", isref, phase=1)
    for nm, c in (("istau", c_istau), ("isref", c_isref)):
        _bool(sp_e, c, f"moe.{nm}_bool")
        sp_e.zero(c.ex * (one - c_b.ex), tag=f"moe.{nm}_act")
        _isum(f"moe.{nm}_sum", c.ex, _vw(fld["is_moe"], iv_e))
    sp_e.zero(c_istau.ex * (c_sel.ex - tau_e), tag="moe.istau_eq")
    sref_v = np.array([r["s_ref"] for r in RT], dtype=np.int64)
    c_sref = _icol("sref", sref_v)
    sp_m.zero((one - ism) * c_sref.ex, tag="moe.sref_dense0")
    sref_e = _vw(c_sref, iv_e)
    sp_e.zero(c_isref.ex * (c_s8.ex - sref_e), tag="moe.isref_eq")
    # normaliser set & softmax / sigmoid scores
    ns_v = np.array([x["norm_set"] for x in LM], dtype=np.int64)
    c_nsa = _icol("ns_all", (ns_v == FMC.NORM_ALL).astype(np.int64))
    c_nsn = _icol("ns_none", (ns_v == FMC.NORM_NONE).astype(np.int64))
    _bool(sp_m, c_nsa, "moe.nsa_bool")
    _bool(sp_m, c_nsn, "moe.nsn_bool")
    sp_m.zero(c_nsa.ex * c_nsn.ex, tag="moe.ns_excl")
    sp_m.zero(fld["norm_set"].ex - (c_nsa.ex + Z.Ex.const(2) * c_nsn.ex), tag="moe.ns_eq")
    N_all = cat("N")
    c_N = sp_e.col("moe.N", N_all, phase=1)
    nsa_e, nsn_e = _vw(c_nsa, iv_e), _vw(c_nsn, iv_e)
    sp_e.zero(c_N.ex - c_valid.ex * ((one - nsa_e - nsn_e) * c_b.ex + nsa_e), tag="moe.N_eq")
    dxu = cat("dxu")
    if not Z.FORCE and int(dxu.min()) < 0:
        raise Z.ProofError("moe.dxu: s_ref is not the maximum over the normaliser set")
    c_dxu = sp_e.col("moe.dxu", dxu, phase=1)
    sp_e.zero(c_dxu.ex - c_N.ex * (sref_e - c_s8.ex), tag="moe.dxu_eq")
    LG.range_check(cir, sp_e, "moe.dxu", c_dxu, dxu, LG.N_LIMBS_U28)
    c_esf, _ = _exp14_capped(cir, sp_e, "moe.esf", c_dxu, dxu)
    fsel = cat("fsel")
    c_fsel = sp_e.col("moe.fsel", fsel, phase=1)
    rf_e = _vw(fld["route_fn"], iv_e)
    sp_e.zero(c_fsel.ex - ((one - rf_e) * c_esf.ex + rf_e * c_sig.ex), tag="moe.fsel_eq")
    D_v = np.array([r["D"] for r in RT], dtype=np.int64)
    c_D = _icol("D", D_v)
    _isum("moe.D_sum", c_N.ex * c_fsel.ex, _vw(c_D, iv_e) - _vw(c_nsn, iv_e) * Z.Ex.const(LG.EXP14_SCALE))
    c_Dm1 = _icol("Dm1", D_v - 1)
    sp_m.zero(c_Dm1.ex - (c_D.ex - one), tag="moe.Dm1_eq")
    LG.range_check(cir, sp_m, "moe.Dm1", c_Dm1, D_v - 1, LG.N_LIMBS_U28)
    c_hD = _icol("hD", D_v // 2)
    c_Dp = _icol("Dpar", D_v & 1)
    _bool(sp_m, c_Dp, "moe.Dpar_bool")
    sp_m.zero(c_D.ex - (Z.Ex.const(2) * c_hD.ex + c_Dp.ex), tag="moe.hD_eq")
    num = cat("num")
    w_e = cat("w")
    c_num = sp_e.col("moe.num", num, phase=1)
    sp_e.zero(c_num.ex - c_b.ex * c_fsel.ex * _vw(fld["rsf_q14"], iv_e), tag="moe.num_eq")
    c_we = sp_e.col("moe.we", w_e, phase=1)
    Dr = np.repeat(D_v, EP)
    rem = num + Dr // 2 - w_e * Dr
    c_rem = sp_e.col("moe.wrem", rem, phase=1)
    sp_e.zero(c_num.ex + _vw(c_hD, iv_e) - (c_we.ex * _vw(c_D, iv_e) + c_rem.ex), tag="moe.w_div")
    LG.range_check(cir, sp_e, "moe.wrem", c_rem, rem, LG.N_LIMBS_U28)
    c_remc = sp_e.col("moe.wremc", Dr - 1 - rem, phase=1)
    sp_e.zero(c_remc.ex - (_vw(c_D, iv_e) - one - c_rem.ex), tag="moe.wremc_eq")
    LG.range_check(cir, sp_e, "moe.wremc", c_remc, Dr - 1 - rem, LG.N_LIMBS_U28)
    LG.range_check(cir, sp_e, "moe.we", c_we, w_e, LG.N_LIMBS_U21)

    # ------------------------------------------------------------------ slot <-> expert bijection
    J = FMC.MOE_TOPK_MAX
    sp_rs = ctx.space("moe.rslot", [("s", max(LG.safe_bits(m * J, min_bits=1), 3 + ib))], padded=False, content=m * J)
    rsv = sp_rs.vars("s")
    act_rs = np.array([1 if j < len(RT[s]["ids"]) else 0 for s in range(m) for j in range(J)], dtype=np.int64)
    id_rs = np.array([RT[s]["ids"][j] if j < len(RT[s]["ids"]) else 0 for s in range(m) for j in range(J)], dtype=np.int64)
    w_rs = np.array([RT[s]["w"][RT[s]["ids"][j]] if j < len(RT[s]["ids"]) else 0 for s in range(m) for j in range(J)],
                    dtype=np.int64)
    c_ract = sp_rs.col("act", act_rs, phase=1)
    _bool(sp_rs, c_ract, "moe.ract_bool")
    j_ex = Z.Ex.atom(Z.IndexP(rsv[:3], 1))
    _bidir_lt(cir, sp_rs, "moe.ract", c_ract, act_rs, j_ex, np.tile(np.arange(J), m), _vw(fld["top_k"], rsv[3:]),
              np.repeat([x["top_k"] for x in LM], J), 5)
    c_rid = sp_rs.col("eid", id_rs, phase=1)
    c_rw = sp_rs.col("w", w_rs, phase=1)
    ob_s = ib
    while (1 << (ob_s + 10)) - m * J * EP < 32:
        ob_s += 1
    sp_oh = ctx.space("moe.oh", [("s", ob_s), ("j", 3), ("e", 7)], padded=False, content=m * J * EP)
    oh = np.zeros((m, J, EP), dtype=np.int64)
    for s in range(m):
        for j, e in enumerate(RT[s]["ids"]):
            oh[s, j, e] = 1
    c_oh = sp_oh.col("oh", oh.reshape(-1), phase=1)
    _bool(sp_oh, c_oh, "moe.oh_bool")
    oe, oj, osv = sp_oh.vars("e"), sp_oh.vars("j"), sp_oh.vars("s")
    v_aie = alph.new("moe.aie", m * EP)
    v_aij = alph.new("moe.aij", m * J)
    a_ie = _vw_alpha(v_aie, oe + osv)
    a_ij = _vw_alpha(v_aij, oj + osv)
    ind_j0 = Z.Ex.atom(Z.SelLt(oj, 1))
    ind_e0 = Z.Ex.atom(Z.SelLt(oe, 1))
    b_oh = Z.Ex.atom(Z.View(c_b.vec, varmap=_fit(oe + osv, c_b.vec.nbits)))
    we_oh = Z.Ex.atom(Z.View(c_we.vec, varmap=_fit(oe + osv, c_we.vec.nbits)))
    cir.sumzero(sp_oh.nv, sp_oh.sel() * a_ie * (c_oh.ex - ind_j0 * b_oh), eq_vars=(), tag="moe.oh_col")
    for nm, row_ex, slot_c in (("row", c_oh.ex, c_ract), ("id", Z.Ex.atom(Z.IndexP(oe, 1)) * c_oh.ex, c_rid),
                               ("w", we_oh * c_oh.ex, c_rw)):
        cir.sumzero(sp_oh.nv, sp_oh.sel() * a_ij * (row_ex - ind_e0 * _vw(slot_c, oj + osv)), eq_vars=(),
                    tag=f"moe.oh_{nm}")
    if not Z.FORCE:
        if not all(oh[s, :, :].sum() == LM[s]["top_k"] for s in range(m)):
            raise Z.ProofError("moe.oh: slot assignment inconsistent with top_k")

    # ------------------------------------------------------------------ expert blocks + weighted combine
    sp_yr = ctx.space("moe.yrow", [("s", LG.safe_grid_s_bits(m, t_o, min_s_bits=sb)), ("o", ob)], padded=False,
                      content=m * t_o)
    v_ayr = alph.new("moe.ayr", m * t_o)
    # aligned exponent eT_max over every active (slot, chunk) of both blocks
    eTmax = np.zeros(m, dtype=np.int64)
    for s, x in enumerate(items):
        cands = []
        meta = LM[s]
        for j, e in enumerate(RT[s]["ids"]):
            ea = int(trace.uni_ea_b[x["t"], x["l"], j])
            for c in range(meta["sk_e"]):
                ti = mc.expert_tile_idx(x["l"], False, "down", e, x["rd"], c)
                cands.append(int(mc.tile_meta[ti, 4]) + ea)
        if meta["has_shared"]:
            ea = int(trace.uni_ea_b[x["t"], x["l"], FMC.MOE_SHARED_SLOT])
            for c in range(meta["sk_s"]):
                cands.append(int(mc.tile_meta[mc.expert_tile_idx(x["l"], True, "down", 0, x["rd"], c), 4]) + ea)
        eTmax[s] = max(cands)
    it_cols["eTmax"] = _icol("eTmax", eTmax)
    it_cols["eTmax_vals"] = eTmax
    rows_r = [(s, items[s]["t"], items[s]["l"], j, id_rs[s * J + j], items[s]["rffe"], items[s]["rd"])
              for s in range(m) for j in range(J)]
    c_dcr, c_dar, dcr, dar = _expert_block(
        ctx, cir, tag="moe.rx_e", env=uenv, routed=True, sp_sl=sp_rs, jb=3, n_sl=m * J, slot_rows=rows_r, mc=mc, io=io,
        it_cols=it_cols, sp_mv=sp_mv, c_xaug=c_xaug, xaug_2d=xaug_2d, c_xaug_abs=c_xaug_abs, c_act=c_ract,
        act_v=act_rs, c_eid=c_rid, eid_v=id_rs, c_w=c_rw, w_v=w_rs, sp_yr=sp_yr, v_ayr=v_ayr, alph=alph,
        binders=binders, pub_model_id=pub_model_id, pub_io_root=pub_trace_root, p2_B=p2_B)
    sp_ss = ctx.space("moe.sslot", [("s", sb)], padded=False, content=m)
    hs_v = np.array([x["has_shared"] for x in LM], dtype=np.int64)
    c_sact = sp_ss.col("act", hs_v, phase=1)
    sp_ss.zero(c_sact.ex - _vw(fld["has_shared"], sp_ss.vars("s")), tag="moe.sact_eq")
    c_sid = sp_ss.col("eid", np.zeros(m, dtype=np.int64), phase=1)
    sp_ss.zero(c_sid.ex, tag="moe.sid0")
    c_sw = sp_ss.col("w", hs_v * LG.EXP14_SCALE, phase=1)
    sp_ss.zero(c_sw.ex - c_sact.ex * Z.Ex.const(LG.EXP14_SCALE), tag="moe.sw_eq")
    rows_s = [(s, items[s]["t"], items[s]["l"], FMC.MOE_SHARED_SLOT, 0, items[s]["rffs"], items[s]["rd"]) for s in range(m)]
    c_dcs, c_das, dcs, das = _expert_block(
        ctx, cir, tag="moe.sh_e", env=uenv, routed=False, sp_sl=sp_ss, jb=0, n_sl=m, slot_rows=rows_s, mc=mc, io=io,
        it_cols=it_cols, sp_mv=sp_mv, c_xaug=c_xaug, xaug_2d=xaug_2d, c_xaug_abs=c_xaug_abs, c_act=c_sact,
        act_v=hs_v, c_eid=c_sid, eid_v=np.zeros(m, dtype=np.int64), c_w=c_sw, w_v=hs_v * LG.EXP14_SCALE, sp_yr=sp_yr,
        v_ayr=v_ayr, alph=alph, binders=binders, pub_model_id=pub_model_id, pub_io_root=pub_trace_root, p2_B=p2_B)
    raw_c = (dcr + dcs).reshape(-1)
    raw_a = (dar + das).reshape(-1)
    if not Z.FORCE and max(abs(int(v)) for v in raw_c) >= (1 << 60):
        raise Z.ProofError("moe.combine: aligned weighted sum exceeds 2^60 (exponent spread too large)")
    c_ycen, ycen = _floor_div(cir, sp_yr, "moe.ycen", c_dcr.ex + c_dcs.ex, raw_c, LG.EXP14_SCALE, 49, 1 << 47)
    c_yad, yad = _floor_div(cir, sp_yr, "moe.yad", c_dar.ex + c_das.ex, raw_a, LG.EXP14_SCALE, 49, 0)
    # certified box around the observed MoE output y_obs on the r_d slice
    ey_b = eTmax - FMC.SCALE_EXP_BIAS - 10
    yobs = np.zeros((m, t_o), dtype=np.int64)
    for s, x in enumerate(items):
        yr = REC[s]["y"]
        yobs[s] = np.rint(yr[x["rd"] * t_o:(x["rd"] + 1) * t_o] * np.ldexp(1.0, int(ey_b[s]) - FMC.SCALE_EXP_BIAS)).astype(np.int64)
    yobs = yobs.reshape(-1)
    d_rad_shift = 7 if kt >= 1024 else 5
    d_rad_add = 64 if kt >= 1024 else 512
    d_slope = 0.004 if kt >= 1024 else 0.015
    drq = yad >> d_rad_shift
    drrem = yad & ((1 << d_rad_shift) - 1)
    drad = np.maximum(np.minimum(np.ceil(d_slope * yad + (2.0 ** -8) * np.abs(ycen)).astype(np.int64) + 48, drq + d_rad_add), 32)
    drcsl = (drq + d_rad_add) - drad
    dsp = drad + yobs - ycen
    dsm = drad - yobs + ycen
    if not Z.FORCE and (int(dsp.min()) < 0 or int(dsm.min()) < 0):
        raise Z.ProofError(f"moe.y certified box violated: min dsp={int(dsp.min())}, dsm={int(dsm.min())}")
    cols = {}
    for nm, arr in (("drq", drq), ("drrem", drrem), ("drad", drad), ("drcsl", drcsl), ("dsp", dsp), ("dsm", dsm),
                    ("yobs", yobs)):
        cols[nm] = sp_yr.col(f"moe.{nm}", arr, phase=1)
    sp_yr.zero(c_yad.ex - (Z.Ex.const(1 << d_rad_shift) * cols["drq"].ex + cols["drrem"].ex), tag="moe.drad_div")
    sp_yr.zero(cols["drcsl"].ex - (cols["drq"].ex + Z.Ex.const(d_rad_add) - cols["drad"].ex), tag="moe.drad_cap")
    sp_yr.zero(cols["dsp"].ex - (cols["drad"].ex + cols["yobs"].ex - c_ycen.ex), tag="moe.ybox_p")
    sp_yr.zero(cols["dsm"].ex - (cols["drad"].ex - cols["yobs"].ex + c_ycen.ex), tag="moe.ybox_m")
    LG.range_check_exact_bits(cir, sp_yr, "moe.drrem", cols["drrem"], drrem, d_rad_shift)
    for nm in ("drq", "drad", "drcsl", "dsp", "dsm"):
        LG.range_check(cir, sp_yr, f"moe.{nm}", cols[nm], {"drq": drq, "drad": drad, "drcsl": drcsl, "dsp": dsp,
                                                          "dsm": dsm}[nm], LG.N_LIMBS_U42)
    # residual weld h_next ~= h_mid + y_obs on the r_d slice
    n_ks = kt // t_o
    v_aro = alph.new("moe.aro", m * t_o, nbits=ob + sb)
    sp_rsl, [c_hm_sl, c_hn_sl] = LG.add_onehot_slice_extract(
        ctx, cir, name="moe.rsl", n_items=m, n_slices=n_ks, slice_w=t_o, sp_vec=sp_mv, c_vec_cols=[c_hm, c_hn],
        vec_arrays_3d=[hm_2d.reshape(m, n_ks, t_o), hn_2d.reshape(m, n_ks, t_o)], sp_slot=sp_m, c_ridx=c_rd,
        ridx_1d=np.array([x["rd"] for x in items]), v_alpha_item=v_am, v_alpha_out=v_aro)
    c_y_rsl = sp_rsl.col("moe.y", yobs, phase=1)
    yv = sp_rsl.vars("o") + sp_rsl.vars("s")
    sp_rsl.zero(c_y_rsl.ex - Z.Ex.atom(Z.View(cols["yobs"].vec, varmap=_fit(yv, cols["yobs"].vec.nbits))),
                tag="moe.y_rsl_eq")
    rd_a = np.array([x["rd"] for x in items])
    LG.add_dyadic_triple_residual(
        cir, tag="moe.res", sp_slot=sp_m, sp_row=sp_rsl, e_nxt_1d=ehn_v, e_cur_1d=ehm_v, e_y_1d=ey_b,
        e_nxt_ex=e_hn_ex, e_cur_ex=e_hm_ex, e_y_ex=it_cols["eTmax"].ex - Z.Ex.const(FMC.SCALE_EXP_BIAS + 10),
        c_hnxt=c_hn_sl, hnxt_2d=hn_2d.reshape(m, n_ks, t_o)[np.arange(m), rd_a],
        c_hcur=c_hm_sl, hcur_2d=hm_2d.reshape(m, n_ks, t_o)[np.arange(m), rd_a],
        c_y=c_y_rsl, y_2d=yobs.reshape(m, t_o), tol_h=96, tol_y=32)

    def _fill(r_gemm, pw_blk_arr, pw_lane_arr):
        alph.fill(r_gemm)
        for fn in binders:
            fn(pw_blk_arr, pw_lane_arr)

    return _fill


# =====================================================================================================================
# Attention-Sink partition gadget (gpt-oss), ready to wire into `llm_v3_attn.py`
# =====================================================================================================================
def add_attention_sink_lse_term(ctx, cir, *, tag: str, sp_row, c_lse8, lse8_vals, c_sink8, sink8_vals, c_has_sink,
                                has_sink_vals):
    """Per-head attention sinks add one virtual key with logit `sink` to the softmax partition:
         `Z_tot = exp(lse) + exp(sink)`,  `o_sink = o * exp(lse) / Z_tot = o * sigmoid(lse - sink)`.
    Inputs on `sp_row` (rows = (query, head)): natural-log-Q8 `lse8` (FlashAttention `softmax_lse * 256`), the
    committed per-head `sink8`, and `has_sink` (0 for sink-free families: `r14 = 2^14`, `lse_tot8 = lse8`).
    Constrains and returns `(c_r14, r14, c_lse_tot8, lse_tot8)`:
      * `r14 = round(2^14 * sigmoid((lse8 - sink8) / 256))` (exp14 table + exact rational rounding box), the factor
        the attention output must be rescaled by (`o_sink = o * r14 / 2^14`);
      * `lse_tot8 = lse8 + delta8` with `exp14(delta8) ~= r14` (table lookup, |exp14(delta8) - r14| <= tol bounded by
        the table step), i.e. `lse_tot = lse - ln(r) = log(exp(lse) + exp(sink))`."""
    lse8 = np.asarray(lse8_vals, dtype=np.int64)
    sink8 = np.asarray(sink8_vals, dtype=np.int64)
    hs = np.asarray(has_sink_vals, dtype=np.int64)
    dq = lse8 - sink8
    c_dq = sp_row.col(f"{tag}.dq", dq, phase=1)
    sp_row.zero(c_dq.ex - (c_lse8.ex - c_sink8.ex), tag=f"{tag}.dq_eq")
    c_sg, sg = _sig14(cir, sp_row, f"{tag}.sg", c_dq, dq)
    r14 = hs * sg + (1 - hs) * LG.EXP14_SCALE
    c_r14 = sp_row.col(f"{tag}.r14", r14, phase=1)
    sp_row.zero(c_r14.ex - (c_has_sink.ex * c_sg.ex + (Z.Ex.const(1) - c_has_sink.ex) * Z.Ex.const(LG.EXP14_SCALE)),
                tag=f"{tag}.r14_eq")
    # delta8 = argmin_d |exp14(d) - r14| (exp14 monotone decreasing; d in [0, EXP14_LEN))
    dlt = np.array([int(np.argmin(np.abs(LG.EXP14_TABLE.astype(np.int64) - int(v)))) for v in r14], dtype=np.int64)
    e14 = LG.EXP14_TABLE[dlt].astype(np.int64)
    c_dlt = sp_row.col(f"{tag}.dlt", dlt, phase=1)
    c_e14 = sp_row.col(f"{tag}.e14", e14, phase=1)
    cir.lookup("exp14", sp_row.nv, [c_dlt.ex, c_e14.ex, Z.Ex.const(1)], sel=sp_row.sel(),
               vals=[dlt, e14, np.ones(sp_row.content, dtype=np.int64)], sel_vals=np.ones(sp_row.content, dtype=np.int64))
    # |e14 - r14| <= step(dlt) <= 64 + r14 / 256 (table resolution): two-sided slack range checks
    tol = 64 + (r14 >> 8)
    c_tq = sp_row.col(f"{tag}.tq", r14 >> 8, phase=1)
    c_tr = sp_row.col(f"{tag}.tr", r14 & 255, phase=1)
    sp_row.zero(c_r14.ex - (Z.Ex.const(256) * c_tq.ex + c_tr.ex), tag=f"{tag}.t_div")
    LG.range_check_exact_bits(cir, sp_row, f"{tag}.tr", c_tr, r14 & 255, 8)
    sp_v = tol + e14 - r14
    sm_v = tol - e14 + r14
    if not Z.FORCE and (int(sp_v.min()) < 0 or int(sm_v.min()) < 0):
        raise Z.ProofError(f"{tag}: exp14(delta) does not match the sink rescale factor")
    c_sp = sp_row.col(f"{tag}.sp", sp_v, phase=1)
    c_sm = sp_row.col(f"{tag}.sm", sm_v, phase=1)
    tol_ex = Z.Ex.const(64) + c_tq.ex
    sp_row.zero(c_sp.ex - (tol_ex + c_e14.ex - c_r14.ex), tag=f"{tag}.p")
    sp_row.zero(c_sm.ex - (tol_ex - c_e14.ex + c_r14.ex), tag=f"{tag}.m")
    LG.range_check(cir, sp_row, f"{tag}.sp", c_sp, sp_v, LG.N_LIMBS_U21)
    LG.range_check(cir, sp_row, f"{tag}.sm", c_sm, sm_v, LG.N_LIMBS_U21)
    lse_tot = lse8 + dlt
    c_lt = sp_row.col(f"{tag}.lse_tot8", lse_tot, phase=1)
    sp_row.zero(c_lt.ex - (c_lse8.ex + c_dlt.ex), tag=f"{tag}.lt_eq")
    return c_r14, r14, c_lt, lse_tot
