# SPDX-License-Identifier: Apache-2.0
"""Top-Level Welded Full-Checkpoint `LLM_INFERENCE_V2` (`v2.0`) Compiler, Prover, & Dual Verifier.

Compiles a complete, zero-gap Transformer response (100% checkpoint-committed + stratified spot-checked: every weight
of the checkpoint is bound into `model_id`, and the sublayer computations are verified on Fiat-Shamir-drawn
prefill / decode pools, not cell by cell) into ONE static
Multi-Phase `FPN2 Relation 2 v2` (`DESC_VERSION_V2 = 2`, `Q >= 128` unique-decoding floor,
`0 B` public weights, `0 B` plaintext activations, `0` `eos_id` / architecture leakage in `pub.bin`):
  1. `p2cfg` + `sp_tok` + `p2st`: opens `CFG_LEAF_IDX` from `Public(model_id)` (committing PRIVATE
     `eos_id`, `tool_end_id`, hidden `sys_tokens`, and all private geometry), binds `req_tokens` &
     `vis_tokens` via `PublicHorner`, enforces 0 EOS in hidden CoT, exact stop/length/`tool_use`
     finish rules, and `St_prev -> St_new`;
  2. `sp_emb`: stratified prefill + decode draws verifying `State(t, 0).h_in == embed_tokens[tok[t]]`;
  3. `sp_attn_sub` (`llm_v3_attn.py`): full-prefix `[0..t]` causal FlashAttention `o` + `softmax_lse`,
     `QK-Norm`, `RoPE`, KV producer, and `o_proj` residual weld `h_mid - h_in == W_o @ o_attn`;
  4. `sp_ffn_sub` (`llm_v3_moe.py`): ONE unified Dense / Sparse-MoE FFN sublayer (a dense MLP is the `is_moe = 0`
     instance in the always-on shared slot): certified router top-k, per-slot gate / up / activation against the
     committed slot-indexed intermediates, and the residual weld `h_in[l+1] ~= h_mid[l] + y_ffn`;
  5. `sp_gen_out`: opens terminal `State(gen_start + g - 1, L)` directly from Quadrant `(0, 0)`,
     verifies `RMSNorm(h_L, final_norm) -> x_final`, opens `lm_head[gen_tok[g]]` from `Public(model_id)`,
     verifies `logit_q8 ≈ lm_head[gen_tok[g]] @ x_final`, and checks stateful `Public(dfa_root)`.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from ..backend import cuda_engine as CE
from ..backend import relation2 as R2
from ..backend.field import CPU as _CPU, ONE, P, ZERO, hadd, hf, hmul
from . import dsl as G
from . import dsl as Z
from . import llm_v3_attn as LA
from . import llm_v3_gadgets as LG
from . import llm_v3_moe as MOE
from . import poseidon2_merkle as P2M
from ..runtime import full_model_commit as FMC
from ..runtime import full_trace_commit as FTC
from ..runtime import full_witness as FW


def _view_p2_hdr(col, sp_p2, r_idx: int, s_vars: list[int]) -> Z.Ex:
    r_bits = sp_p2.axes[1][1]
    r_fix = [("const", (r_idx >> b) & 1) for b in range(r_bits)]
    return Z.Ex.atom(Z.View(col.vec, varmap=r_fix + s_vars))


def compile_and_prove_llm_v3(
    env: FTC.FullInferenceEnvelope,
    stmt: FTC.FullInferenceStatement,
    wit: FW.FullInferenceWitness,
    *,
    engine=None,
    queries: int = 128,
    gkr_masks: int = 8,
    rng=None,
    profile: dict = R2.LLM_STD_V1,
    _allow_weak_queries_for_test: bool = False,
    _desc_only: bool = False,
) -> R2.Relation2Artifacts:
    with CE.py_serial():
        compiled = _compile_llm_v3_circuit_only(env, stmt, wit, engine=engine, _desc_only=_desc_only)
    return prove_compiled_llm_v3(
        compiled, stmt, engine=engine, queries=queries, gkr_masks=gkr_masks, rng=rng, profile=profile,
        _allow_weak_queries_for_test=_allow_weak_queries_for_test, _desc_only=_desc_only,
    )


def prove_compiled_llm_v3(
    compiled,
    stmt: FTC.FullInferenceStatement,
    *,
    engine=None,
    queries: int = 128,
    gkr_masks: int = 8,
    rng=None,
    profile: dict = R2.LLM_STD_V1,
    _allow_weak_queries_for_test: bool = False,
    _desc_only: bool = False,
) -> R2.Relation2Artifacts:
    """Prove the output of `_compile_llm_v3_circuit_only` (lets `BatchProver` compile circuits elsewhere)."""
    cir, _fill_p10, ch_map, pub_vals, pub_seqs, horner_atoms = compiled
    return R2.prove_relation2_multiphase(
        cir,
        [(1, 4, None), (10, 0, _fill_p10)],
        ch_map,
        stmt.canonical_bytes(),
        public_vals=pub_vals,
        public_seqs=pub_seqs,
        public_horner_atoms=horner_atoms,
        profile=profile,
        engine=engine,
        queries=queries,
        gkr_masks=gkr_masks,
        rng=rng,
        _allow_weak_queries_for_test=_allow_weak_queries_for_test,
        _desc_only=_desc_only,
    )


def _compile_llm_v3_circuit_only(
    env: FTC.FullInferenceEnvelope,
    stmt: FTC.FullInferenceStatement,
    wit: FW.FullInferenceWitness,
    *,
    engine=None,
    _desc_only: bool = False,
):
    p2_B = _CPU
    if engine is not None and hasattr(engine, "cp"):
        p2_B = getattr(engine, "_fpn_p2_backend", None)
        if p2_B is None:
            try:
                from ..backend import field_gpu as FG
                p2_B = FG.GpuBackend()
                engine._fpn_p2_backend = p2_B
            except Exception:
                p2_B = _CPU

    ctx = G.Ctx(not _desc_only)
    cir = ctx.cir
    menv = env.menv
    g = wit.geom
    kt = menv.k_tile
    k_bits = (kt - 1).bit_length()
    n_vw = menv.n_vec_data_blocks
    quarter = 1 << (env.trace_tree_depth - 2)

    pub_vals = stmt.public_vals()
    pub_seqs = stmt.public_seqs()
    pub_atoms = [R2.PublicAtom(i, pub_vals[i]) for i in range(FTC.FullInferenceStatement.N_PUBLIC_VALS)]
    pub_model_id = pub_atoms[0:4]
    pub_trace_root = pub_atoms[4:8]
    pub_spot_seed = pub_atoms[8:12]
    pub_dfa_root = pub_atoms[12:16]
    pub_st_prev = pub_atoms[16:20]
    pub_st_new = pub_atoms[20:24]
    pub_req_dig = pub_atoms[24:26]
    pub_vis_dig = pub_atoms[26:28]
    pub_n_req = pub_atoms[28]
    pub_n_vis = pub_atoms[29]
    pub_finish = pub_atoms[30]
    pub_max_tok = pub_atoms[31]
    pub_temp = pub_atoms[32]
    pub_top_p = pub_atoms[33]
    pub_dfa_act = pub_atoms[34]
    pub_dfa_init = pub_atoms[35]

    ch_tok = R2.ChallengeAtom(phase=0, idx=0)
    ch_gemm = R2.ChallengeAtom(phase=0, idx=1)
    ch_lane = R2.ChallengeAtom(phase=0, idx=2)
    ch_blk = R2.ChallengeAtom(phase=0, idx=3)
    ph_req = R2.PublicHornerAtom(seq_idx=0, phase=0, ch_idx=0)
    ph_vis = R2.PublicHornerAtom(seq_idx=1, phase=0, ch_idx=0)

    LG.add_rng128_and_exp14_tables(ctx, cir)

    max_blk_len = max(
        menv.n_w_data_blocks, n_vw, env.n_kv_page_words // 8, env.max_q_heads // 8,
        menv.n_qk_words // 8, menv.n_rope_words // 8, 2,
    )
    pw_blk_nb = LG.safe_bits(max_blk_len, min_bits=6)
    v_pw_blk = LG.add_pow_vec(cir, "bind.pw_blk", pw_blk_nb, max_blk_len, ch_blk)
    v_pw_lane = LG.add_pow_vec(cir, "bind.pw_lane", 6, 8, ch_lane)

    # =========================================================================
    # 1. `p2cfg` (`CFG_LEAF_IDX` in `Public(model_id)`) + `p2st` + `sp_tok`
    # =========================================================================
    # ONE unified Dense / Sparse-MoE / Sinks / MLA circuit: the private cfg leaf is the dense cfg ABI (identical block /
    # lane positions, incl. hidden `sys_tokens`) followed by the MoE extension blocks (`DOM_MOE_CFG`).
    if wit.unified is None:
        raise ValueError("llm_v3 requires a unified witness (wit.unified = {'mc', 'trace'})")
    u_mc = wit.unified["mc"]
    cfg_words = u_mc.cfg_leaf_words()
    n_cfg_blk = FMC.moe_n_cfg_blocks(menv)
    cfg_dom = FMC.DOM_MOE_CFG
    sp_cfg, _, c_cfg_msg, _, c_cfg_iacc, cfg_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "p2cfg", n_items=1, n_sponge_blocks=n_cfg_blk, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=cfg_words.reshape(1, n_cfg_blk, 8),
        siblings_3d=wit.cfg_siblings[None, :, :], dir_bits_2d=wit.cfg_dir_bits[None, :],
        domain_sponge=cfg_dom, B=p2_B,
    )
    sp_cfg.zero(sp_cfg.ind(s=0, r=cfg_ml) * (c_cfg_iacc.ex - Z.Ex.const(menv.cfg_leaf_idx % P)), tag="cfg.idx_pin")

    # `p2st`: Salted Multi-Turn `St_prev -> St_new` (`s = 0` opens `St_prev`, `s = 1` commits `St_new`!)
    hb = env.hist_blocks
    n_st_blks = env.n_st_anchor_blocks
    st_msgs_3d = np.stack([
        wit.prev_st_words.reshape(n_st_blks, 8),
        wit.next_st_words.reshape(n_st_blks, 8),
    ], axis=0)
    sp_p2st, pose_p2st, c_st_msg, _, st_last_r = P2M.add_fixed_sponge_region(
        ctx, "p2st", n_items=2, n_sponge_blocks=n_st_blks, msg_words_3d=st_msgs_3d,
        domain_sponge=FTC.DOM_STATE_ANCHOR, out_pub_atoms=None, B=p2_B,
    )

    # `sp_tok`: Global Token Chain (`sys -> hist -> req -> cot -> vis -> stop -> pad`)
    # ZERO `eos_id` / `tool_end_id` in `vis_tokens`, ZERO prior `cot` in `req_tokens`, ZERO `n_cot` leak on `length`!
    n_tok_cap = (1 << env.tok_bits) - 64
    sp_tok = ctx.space("tok", [("t", env.tok_bits)], padded=False, content=n_tok_cap)
    full_toks = (
        list(wit.sys_tokens) + list(wit.hist_tokens) + list(wit.req_tokens)
        + list(wit.cot_tokens) + list(wit.vis_tokens) + list(wit.stop_tokens)
    )
    if len(full_toks) > n_tok_cap - 1:
        raise ValueError(f"token chain {len(full_toks)} exceeds cap {n_tok_cap - 1}")

    tok_arr = np.zeros(n_tok_cap, dtype=np.int64)
    is_sys = np.zeros(n_tok_cap, dtype=np.uint8)
    is_hist = np.zeros(n_tok_cap, dtype=np.uint8)
    is_req = np.zeros(n_tok_cap, dtype=np.uint8)
    is_cot = np.zeros(n_tok_cap, dtype=np.uint8)
    is_vis = np.zeros(n_tok_cap, dtype=np.uint8)
    is_stop = np.zeros(n_tok_cap, dtype=np.uint8)
    is_pad = np.zeros(n_tok_cap, dtype=np.uint8)
    off = 0
    for fl, seq in (
        (is_sys, wit.sys_tokens),
        (is_hist, wit.hist_tokens),
        (is_req, wit.req_tokens),
        (is_cot, wit.cot_tokens),
        (is_vis, wit.vis_tokens),
        (is_stop, wit.stop_tokens),
    ):
        ln = len(seq)
        if ln:
            tok_arr[off:off + ln] = seq
            fl[off:off + ln] = 1
            off += ln
    is_pad[off:] = 1
    is_nh = (is_hist + is_req + is_cot + is_vis + is_stop).astype(np.uint8)
    is_dfa_seg = is_vis.copy()

    is_eos = ((tok_arr == g.eos_id) & (is_pad == 0)).astype(np.uint8)
    is_tool = ((tok_arr == g.tool_end_id) & (is_pad == 0)).astype(np.uint8)
    is_tend = ((tok_arr == g.think_end_id) & (is_pad == 0)).astype(np.uint8)
    inv_neos = np.zeros(n_tok_cap, dtype=np.uint64)
    inv_ntool = np.zeros(n_tok_cap, dtype=np.uint64)
    inv_ntend = np.zeros(n_tok_cap, dtype=np.uint64)
    for i in range(n_tok_cap):
        if is_pad[i] == 0:
            de = (int(tok_arr[i]) - int(g.eos_id)) % P
            dt = (int(tok_arr[i]) - int(g.tool_end_id)) % P
            dte = (int(tok_arr[i]) - int(g.think_end_id)) % P
            if is_eos[i] == 0 and de != 0:
                inv_neos[i] = pow(de, P - 2, P)
            if is_tool[i] == 0 and dt != 0:
                inv_ntool[i] = pow(dt, P - 2, P)
            if is_tend[i] == 0 and dte != 0:
                inv_ntend[i] = pow(dte, P - 2, P)

    cnt_sys = np.zeros(n_tok_cap, dtype=np.int64)
    cnt_hist = np.zeros(n_tok_cap, dtype=np.int64)
    cnt_req = np.zeros(n_tok_cap, dtype=np.int64)
    cnt_cot = np.zeros(n_tok_cap, dtype=np.int64)
    cnt_vis = np.zeros(n_tok_cap, dtype=np.int64)
    cnt_stop = np.zeros(n_tok_cap, dtype=np.int64)
    cnt_dfa = np.zeros(n_tok_cap, dtype=np.int64)
    for i in range(n_tok_cap - 1):
        cnt_sys[i + 1] = cnt_sys[i] + int(is_sys[i])
        cnt_hist[i + 1] = cnt_hist[i] + int(is_hist[i])
        cnt_req[i + 1] = cnt_req[i] + int(is_req[i])
        cnt_cot[i + 1] = cnt_cot[i] + int(is_cot[i])
        cnt_vis[i + 1] = cnt_vis[i] + int(is_vis[i])
        cnt_stop[i + 1] = cnt_stop[i] + int(is_stop[i])
        cnt_dfa[i + 1] = cnt_dfa[i] + int(is_dfa_seg[i])

    n_prompt = int(cnt_sys[-1] + cnt_hist[-1] + cnt_req[-1])
    n_gen = int(cnt_cot[-1] + cnt_vis[-1] + cnt_stop[-1])
    n_nh = int(cnt_hist[-1] + cnt_req[-1] + cnt_cot[-1] + cnt_vis[-1] + cnt_stop[-1])
    n_dfa_steps = int(cnt_dfa[-1])
    has_gen = 1 if n_gen >= 1 else 0
    n_exec = n_prompt + n_gen - has_gen
    prefill_cnt = n_prompt
    decode_start = max(0, n_prompt - 1)
    decode_cnt = max(1, n_gen)

    vis_rem = int(stmt.max_tokens) - int(cnt_vis[-1])
    cot_rem = int(g.priv_max_cot) - int(cnt_cot[-1])

    stp_fp4 = stmt.st_prev_fp4()
    stp_nz_b = [1 if int(x) % P != 0 else 0 for x in stp_fp4]
    stp_inv = [pow(int(x) % P, P - 2, P) if b == 1 else 0 for x, b in zip(stp_fp4, stp_nz_b)]
    has_prev_st = 1 if any(stp_nz_b) else 0

    if not Z.FORCE:
        if stmt.finish_reason not in (0, 1, 2):
            raise Z.ProofError(f"invalid finish_reason {stmt.finish_reason}")
        if vis_rem < 0 or cot_rem < 0 or n_gen < 0 or n_prompt < 1:
            raise Z.ProofError(
                f"invalid counts n_prompt={n_prompt}, n_vis={int(cnt_vis[-1])}/{stmt.max_tokens}, "
                f"n_cot={int(cnt_cot[-1])}/{g.priv_max_cot}"
            )
        if stmt.finish_reason == 1 and (vis_rem * cot_rem) != 0:
            raise Z.ProofError("length finish requires either n_vis == max_tokens or n_cot == priv_max_cot")
        if stmt.finish_reason in (0, 2) and int(cnt_stop[-1]) != 1:
            raise Z.ProofError("stop/tool finish requires exact 1 private stop token")
        if stmt.finish_reason == 1 and int(cnt_stop[-1]) != 0:
            raise Z.ProofError("length finish requires 0 stop tokens")
        if int(stmt.dfa_active) == 1:
            if stmt.finish_reason == 1 or n_dfa_steps < 1:
                raise Z.ProofError("strict JSON Schema (dfa_active == 1) requires non-empty non-truncated reply")
            if n_dfa_steps > env.max_dfa_vis:
                raise Z.ProofError("visible schema tokens exceed max_dfa_vis")
        else:
            if stmt.dfa_root != (0, 0, 0, 0):
                raise Z.ProofError("inactive schema requires dfa_root == (0, 0, 0, 0)")
        if stmt.finish_reason in (0, 2) and int(cnt_cot[-1]) > 0:
            if int(wit.cot_tokens[-1]) != int(g.think_end_id) or any(int(x) == int(g.think_end_id) for x in wit.cot_tokens[:-1]):
                raise Z.ProofError("non-empty cot on stop/tool_use must end at the first think_end_id")
        if has_prev_st == 0 and int(cnt_hist[-1]) != 0:
            raise Z.ProofError("genesis St_prev == 0 requires hist_tokens == []")
        if n_nh > hb * 8:
            raise Z.ProofError("context_capacity_exceeded")

    dfa_st_tok = np.zeros(n_tok_cap, dtype=np.int64)
    dfa_nxt_tok = np.zeros(n_tok_cap, dtype=np.int64)
    dfa_start = int(cnt_sys[-1] + cnt_hist[-1] + cnt_req[-1] + cnt_cot[-1])
    for vi in range(n_dfa_steps):
        dfa_st_tok[dfa_start + vi] = int(wit.vis_dfa_states[vi])
        dfa_nxt_tok[dfa_start + vi] = int(wit.vis_dfa_states[vi + 1])

    is_fps = np.zeros(n_tok_cap, dtype=np.uint8)
    is_fps[int(cnt_sys[-1])] = 1

    c_tok = sp_tok.col("id", tok_arr, phase=1)
    LG.range_check(cir, sp_tok, "tok.id", c_tok, tok_arr, LG.N_LIMBS_U21)
    c_sys = sp_tok.col("sys", is_sys, phase=1)
    c_hist = sp_tok.col("hist", is_hist, phase=1)
    c_req = sp_tok.col("req", is_req, phase=1)
    c_cot = sp_tok.col("cot", is_cot, phase=1)
    c_vis = sp_tok.col("vis", is_vis, phase=1)
    c_stop = sp_tok.col("stop", is_stop, phase=1)
    c_pad = sp_tok.col("pad", is_pad, phase=1)
    c_fps = sp_tok.col("fps", is_fps, phase=1)
    c_eos = sp_tok.col("eos", is_eos, phase=1)
    c_tool = sp_tok.col("tool", is_tool, phase=1)
    c_tend = sp_tok.col("tend", is_tend, phase=1)
    c_ineos = sp_tok.col("inv_neos", inv_neos, phase=1)
    c_intool = sp_tok.col("inv_ntool", inv_ntool, phase=1)
    c_intend = sp_tok.col("inv_ntend", inv_ntend, phase=1)
    c_csys = sp_tok.col("csys", cnt_sys, phase=1)
    c_chist = sp_tok.col("chist", cnt_hist, phase=1)
    c_creq = sp_tok.col("creq", cnt_req, phase=1)
    c_ccot = sp_tok.col("ccot", cnt_cot, phase=1)
    c_cvis = sp_tok.col("cvis", cnt_vis, phase=1)
    c_cstop = sp_tok.col("cstop", cnt_stop, phase=1)
    c_cdfa = sp_tok.col("cdfa", cnt_dfa, phase=1)
    c_dfa_st = sp_tok.col("dfa_st", dfa_st_tok, phase=1)
    c_dfa_nxt = sp_tok.col("dfa_nxt", dfa_nxt_tok, phase=1)

    # Broadcast private `eos_id`, `tool_end_id`, `think_end_id`, `n_sys_cfg`, & `priv_max_cot` from `p2cfg` onto `sp_tok`!
    c_priv_eos = sp_tok.col("priv_eos", np.full(n_tok_cap, g.eos_id, dtype=np.int64), phase=1)
    c_priv_tool = sp_tok.col("priv_tool", np.full(n_tok_cap, g.tool_end_id, dtype=np.int64), phase=1)
    c_priv_tend = sp_tok.col("priv_tend", np.full(n_tok_cap, g.think_end_id, dtype=np.int64), phase=1)
    c_cfg_nsys = sp_tok.col("cfg_nsys", np.full(n_tok_cap, len(wit.sys_tokens), dtype=np.int64), phase=1)
    c_priv_mcot = sp_tok.col("priv_mcot", np.full(n_tok_cap, g.priv_max_cot, dtype=np.int64), phase=1)
    LG.bind_scalar_from_space(cir, dst_sp=sp_tok, dst_col=c_priv_eos, src_vec=c_cfg_msg[0].vec, src_offset=3, tag="tok.priv_eos")
    LG.bind_scalar_from_space(cir, dst_sp=sp_tok, dst_col=c_priv_tool, src_vec=c_cfg_msg[1].vec, src_offset=3, tag="tok.priv_tool")
    LG.bind_scalar_from_space(cir, dst_sp=sp_tok, dst_col=c_cfg_nsys, src_vec=c_cfg_msg[2].vec, src_offset=3, tag="tok.cfg_nsys")
    LG.bind_scalar_from_space(cir, dst_sp=sp_tok, dst_col=c_priv_mcot, src_vec=c_cfg_msg[4].vec, src_offset=4, tag="tok.priv_mcot")
    LG.bind_scalar_from_space(cir, dst_sp=sp_tok, dst_col=c_priv_tend, src_vec=c_cfg_msg[5].vec, src_offset=4, tag="tok.priv_tend")

    for nm_b, cb in (
        ("sys", c_sys), ("hist", c_hist), ("req", c_req), ("cot", c_cot),
        ("vis", c_vis), ("stop", c_stop), ("pad", c_pad), ("fps", c_fps),
        ("eos", c_eos), ("tool", c_tool), ("tend", c_tend),
    ):
        sp_tok.zero(cb.ex * (cb.ex - Z.Ex.const(1)), tag=f"tok.{nm_b}_bool")
    sp_tok.zero(c_sys.ex + c_hist.ex + c_req.ex + c_cot.ex + c_vis.ex + c_stop.ex + c_pad.ex - Z.Ex.const(1), tag="tok.onehot")
    sp_tok.zero(c_pad.ex * c_tok.ex, tag="tok.pad_id0")
    sp_tok.zero(c_pad.ex * c_eos.ex, tag="tok.pad_eos0")
    sp_tok.zero(c_pad.ex * c_tool.ex, tag="tok.pad_tool0")
    sp_tok.zero(c_pad.ex * c_tend.ex, tag="tok.pad_tend0")
    sp_tok.zero(c_eos.ex * (c_tok.ex - c_priv_eos.ex), tag="tok.eos_eq")
    sp_tok.zero((Z.Ex.const(1) - c_pad.ex - c_eos.ex) * ((c_tok.ex - c_priv_eos.ex) * c_ineos.ex - Z.Ex.const(1)), tag="tok.eos_ne")
    sp_tok.zero((c_pad.ex + c_eos.ex) * c_ineos.ex, tag="tok.ineos_zoff")
    sp_tok.zero(c_tool.ex * (c_tok.ex - c_priv_tool.ex), tag="tok.tool_eq")
    sp_tok.zero((Z.Ex.const(1) - c_pad.ex - c_tool.ex) * ((c_tok.ex - c_priv_tool.ex) * c_intool.ex - Z.Ex.const(1)), tag="tok.tool_ne")
    sp_tok.zero((c_pad.ex + c_tool.ex) * c_intool.ex, tag="tok.intool_zoff")
    sp_tok.zero(c_tend.ex * (c_tok.ex - c_priv_tend.ex), tag="tok.tend_eq")
    sp_tok.zero((Z.Ex.const(1) - c_pad.ex - c_tend.ex) * ((c_tok.ex - c_priv_tend.ex) * c_intend.ex - Z.Ex.const(1)), tag="tok.tend_ne")
    sp_tok.zero((c_pad.ex + c_tend.ex) * c_intend.ex, tag="tok.intend_zoff")
    sp_tok.zero(c_cot.ex * c_eos.ex, tag="tok.no_eos_in_cot")
    sp_tok.zero(c_cot.ex * c_tool.ex, tag="tok.no_tool_in_cot")
    # Pure visible content tokens NEVER contain `eos_id` or `tool_end_id`!
    sp_tok.zero(c_vis.ex * (c_eos.ex + c_tool.ex), tag="tok.no_stop_in_vis")

    sel_t_step = sp_tok.lt("t", n_tok_cap - 1)
    ind0_t = sp_tok.ind(t=0)
    ind_last_t = sp_tok.ind(t=n_tok_cap - 1)
    sel_not_last_t = sp_tok.sel() - ind_last_t
    nxt_sys, nxt_hist, nxt_req, nxt_cot, nxt_vis, nxt_stop, nxt_pad = (
        c.on(sp_tok, shift=1) for c in (c_sys, c_hist, c_req, c_cot, c_vis, c_stop, c_pad)
    )
    sp_tok.zero(ind_last_t * (Z.Ex.const(1) - c_pad.ex), tag="tok.last_pad")
    sp_tok.zero(sel_t_step * c_hist.ex * nxt_sys, tag="tok.ord_hs")
    sp_tok.zero(sel_t_step * c_req.ex * (nxt_sys + nxt_hist), tag="tok.ord_rp")
    sp_tok.zero(sel_t_step * c_cot.ex * (nxt_sys + nxt_hist + nxt_req), tag="tok.ord_cp")
    sp_tok.zero(sel_t_step * c_vis.ex * (nxt_sys + nxt_hist + nxt_req + nxt_cot), tag="tok.ord_vp")
    sp_tok.zero(sel_t_step * c_stop.ex * (nxt_sys + nxt_hist + nxt_req + nxt_cot + nxt_vis), tag="tok.ord_stp")
    sp_tok.zero(sel_t_step * c_pad.ex * (Z.Ex.const(1) - nxt_pad), tag="tok.ord_pp")

    # `c_fps` == 1 iff `t == n_sys` (unique boundary right after `sys_tokens`)
    sp_tok.zero(ind0_t * (c_fps.ex - (Z.Ex.const(1) - c_sys.ex)), tag="tok.fps_init")
    sp_tok.zero(sel_t_step * (c_fps.on(sp_tok, shift=1) - c_sys.ex * (Z.Ex.const(1) - nxt_sys)), tag="tok.fps_step")

    c_dfa_seg_ex = c_vis.ex
    nxt_dfa_seg_ex = nxt_vis
    for nm_c, cc_c, fl_ex in (
        ("csys", c_csys, c_sys.ex),
        ("chist", c_chist, c_hist.ex),
        ("creq", c_creq, c_req.ex),
        ("ccot", c_ccot, c_cot.ex),
        ("cvis", c_cvis, c_vis.ex),
        ("cstop", c_cstop, c_stop.ex),
        ("cdfa", c_cdfa, c_dfa_seg_ex),
    ):
        sp_tok.zero(ind0_t * cc_c.ex, tag=f"tok.{nm_c}_init")
        sp_tok.zero(sel_t_step * (cc_c.on(sp_tok, shift=1) - cc_c.ex - fl_ex), tag=f"tok.{nm_c}_step")
    sp_tok.zero(ind_last_t * (c_csys.ex - c_cfg_nsys.ex), tag="tok.nsys_eq")
    sp_tok.zero(ind_last_t * (c_creq.ex - Z.Ex.atom(pub_n_req)), tag="tok.nreq_pub")
    sp_tok.zero(ind_last_t * (c_cvis.ex - Z.Ex.atom(pub_n_vis)), tag="tok.nvis_pub")

    # Exact finish_reason modes `{0: eos, 1: length, 2: tool_use}` with PRIVATE `stop` token & ZERO `n_cot` leak!
    f_is_0 = 1 if stmt.finish_reason == 0 else 0
    f_is_1 = 1 if stmt.finish_reason == 1 else 0
    f_is_2 = 1 if stmt.finish_reason == 2 else 0
    c_f0 = sp_tok.col("fin0", np.full(n_tok_cap, f_is_0, dtype=np.uint8), phase=1)
    c_f1 = sp_tok.col("fin1", np.full(n_tok_cap, f_is_1, dtype=np.uint8), phase=1)
    c_f2 = sp_tok.col("fin2", np.full(n_tok_cap, f_is_2, dtype=np.uint8), phase=1)
    for nm_f, cf in (("f0", c_f0), ("f1", c_f1), ("f2", c_f2)):
        sp_tok.zero(cf.ex * (cf.ex - Z.Ex.const(1)), tag=f"tok.{nm_f}_bool")
    sp_tok.zero(c_f0.ex + c_f1.ex + c_f2.ex - Z.Ex.const(1), tag="tok.fin_onehot")
    sp_tok.zero(Z.Ex.atom(pub_finish) - (c_f1.ex + Z.Ex.const(2) * c_f2.ex), tag="tok.fin_pub")
    sp_tok.zero(ind_last_t * (c_cstop.ex - (c_f0.ex + c_f2.ex)), tag="tok.nstop_eq")
    sp_tok.zero(c_f0.ex * c_stop.ex * (Z.Ex.const(1) - c_eos.ex), tag="tok.fin0_eos")
    sp_tok.zero(c_f2.ex * c_stop.ex * (Z.Ex.const(1) - c_tool.ex), tag="tok.fin2_tool")
    # Strict JSON Schema (`dfa_active == 1`) FORBIDS truncated `length` finish,
    # AND when `dfa_active == 0`, enforces `Public(dfa_root) == (0, 0, 0, 0)` (zero tokenizer fingerprint)!
    sp_tok.zero(Z.Ex.atom(pub_dfa_act) * c_f1.ex, tag="tok.dfa_no_len_trunc")
    for j in range(4):
        sp_tok.zero(ind0_t * (Z.Ex.const(1) - Z.Ex.atom(pub_dfa_act)) * Z.Ex.atom(pub_dfa_root[j]), tag=f"tok.dfaroot_z{j}")

    # Exact `</think>` (`think_end_id`) boundary on `cot`:
    #   (1) No interior `cot` token (`c_cot[t] == 1` and `c_cot[t+1] == 1`) may equal `think_end_id`;
    #   (2) Whenever `cot` is followed by `vis` OR `stop` (`nxt_vis + nxt_stop == 1`, covering BOTH
    #       `stop`/`tool_use` AND `length`-finish with `n_vis > 0`), the final `cot` token MUST equal
    #       `think_end_id`! (Only `length`-finish with `n_vis == 0` where `priv_max_cot` was exhausted
    #       directly into `pad` has `nxt_vis + nxt_stop == 0`.)
    sp_tok.zero(sel_t_step * c_cot.ex * nxt_cot * c_tend.ex, tag="tok.cot_no_inner_tend")
    sp_tok.zero(
        sel_t_step * c_cot.ex * (nxt_vis + nxt_stop) * (Z.Ex.const(1) - c_tend.ex),
        tag="tok.cot_ends_tend",
    )

    vrem_arr = np.zeros(n_tok_cap, dtype=np.int64)
    crem_arr = np.zeros(n_tok_cap, dtype=np.int64)
    rprod_arr = np.zeros(n_tok_cap, dtype=np.int64)
    vrem_arr[-1] = max(0, vis_rem)
    crem_arr[-1] = max(0, cot_rem)
    rprod_arr[-1] = vrem_arr[-1] * crem_arr[-1]
    c_vrem = sp_tok.col("vis_rem", vrem_arr, phase=1)
    c_crem = sp_tok.col("cot_rem", crem_arr, phase=1)
    c_rprod = sp_tok.col("rem_prod", rprod_arr, phase=1)
    sp_tok.zero(ind_last_t * (c_vrem.ex - (Z.Ex.atom(pub_max_tok) - c_cvis.ex)), tag="tok.vrem_eq")
    sp_tok.zero(ind_last_t * (c_crem.ex - (c_priv_mcot.ex - c_ccot.ex)), tag="tok.crem_eq")
    sp_tok.zero(sel_not_last_t * c_vrem.ex, tag="tok.vrem_zoff")
    sp_tok.zero(sel_not_last_t * c_crem.ex, tag="tok.crem_zoff")
    sp_tok.zero(c_rprod.ex - c_vrem.ex * c_crem.ex, tag="tok.rprod_eq")
    sp_tok.zero(c_f1.ex * ind_last_t * c_rprod.ex, tag="tok.fin1_cap")
    LG.range_check(cir, sp_tok, "tok.vrem", c_vrem, vrem_arr, LG.N_LIMBS_U35)
    LG.range_check(cir, sp_tok, "tok.crem", c_crem, crem_arr, LG.N_LIMBS_U35)

    # Bijective `has_prev_st` (`1` iff `Public(St_prev) != 0`) & `p2st` anchor verification!
    c_stp_b = [sp_tok.col(f"stp_b{j}", np.full(n_tok_cap, stp_nz_b[j], dtype=np.uint8), phase=1) for j in range(4)]
    c_stp_inv = [sp_tok.col(f"stp_inv{j}", np.full(n_tok_cap, stp_inv[j], dtype=np.uint64), phase=1) for j in range(4)]
    z01_val = (1 - stp_nz_b[0]) * (1 - stp_nz_b[1])
    z23_val = (1 - stp_nz_b[2]) * (1 - stp_nz_b[3])
    c_stp_z01 = sp_tok.col("stp_z01", np.full(n_tok_cap, z01_val, dtype=np.uint8), phase=1)
    c_stp_z23 = sp_tok.col("stp_z23", np.full(n_tok_cap, z23_val, dtype=np.uint8), phase=1)
    c_hpst = sp_tok.col("has_prev_st", np.full(n_tok_cap, has_prev_st, dtype=np.uint8), phase=1)
    for j in range(4):
        sp_tok.zero(sel_t_step * (c_stp_b[j].on(sp_tok, shift=1) - c_stp_b[j].ex), tag=f"tok.stpb{j}_c")
        sp_tok.zero(sel_t_step * (c_stp_inv[j].on(sp_tok, shift=1) - c_stp_inv[j].ex), tag=f"tok.stpi{j}_c")
        sp_tok.zero(c_stp_b[j].ex * (c_stp_b[j].ex - Z.Ex.const(1)), tag=f"tok.stpb{j}_bool")
        sp_tok.zero((Z.Ex.const(1) - c_stp_b[j].ex) * Z.Ex.atom(pub_st_prev[j]), tag=f"tok.stpb{j}_z")
        sp_tok.zero(c_stp_b[j].ex * (Z.Ex.atom(pub_st_prev[j]) * c_stp_inv[j].ex - Z.Ex.const(1)), tag=f"tok.stpb{j}_nz")
        sp_tok.zero((Z.Ex.const(1) - c_stp_b[j].ex) * c_stp_inv[j].ex, tag=f"tok.stpi{j}_zoff")
    sp_tok.zero(c_stp_z01.ex - (Z.Ex.const(1) - c_stp_b[0].ex) * (Z.Ex.const(1) - c_stp_b[1].ex), tag="tok.stpz01")
    sp_tok.zero(c_stp_z23.ex - (Z.Ex.const(1) - c_stp_b[2].ex) * (Z.Ex.const(1) - c_stp_b[3].ex), tag="tok.stpz23")
    sp_tok.zero(c_hpst.ex - (Z.Ex.const(1) - c_stp_z01.ex * c_stp_z23.ex), tag="tok.hpst_eq")
    sp_tok.zero((Z.Ex.const(1) - c_hpst.ex) * ind_last_t * c_chist.ex, tag="tok.gen_hist_zero")

    c_nnh = sp_tok.col("nnh", np.full(n_tok_cap, n_nh, dtype=np.int64), phase=1)
    sp_tok.zero(sel_t_step * (c_nnh.on(sp_tok, shift=1) - c_nnh.ex), tag="tok.nnh_const")
    sp_tok.zero(ind_last_t * (c_nnh.ex - (c_chist.ex + c_creq.ex + c_ccot.ex + c_cvis.ex + c_cstop.ex)), tag="tok.nnh_eq")

    # Bind `has_prev_st`, `n_hist`, & `n_nh` onto `sp_p2st` and pin `St_prev` (`s=0`) + `St_new` (`s=1`)!
    c_st_hp = sp_p2st.col("hpst", np.full(sp_p2st.content, has_prev_st, dtype=np.uint8), phase=1)
    c_st_nhist = sp_p2st.col("nhist", np.full(sp_p2st.content, int(cnt_hist[-1]), dtype=np.int64), phase=1)
    c_st_nnh = sp_p2st.col("nnh", np.full(sp_p2st.content, n_nh, dtype=np.int64), phase=1)
    LG.bind_scalar_from_space(cir, dst_sp=sp_p2st, dst_col=c_st_hp, src_vec=c_hpst.vec, src_offset=n_tok_cap - 1, tag="p2st.hpst")
    LG.bind_scalar_from_space(cir, dst_sp=sp_p2st, dst_col=c_st_nhist, src_vec=c_chist.vec, src_offset=n_tok_cap - 1, tag="p2st.nhist")
    LG.bind_scalar_from_space(cir, dst_sp=sp_p2st, dst_col=c_st_nnh, src_vec=c_nnh.vec, src_offset=n_tok_cap - 1, tag="p2st.nnh")

    ind_s0_st = sp_p2st.ind(s=0)
    for j in range(8):
        sp_p2st.zero(ind_s0_st * (Z.Ex.const(1) - c_st_hp.ex) * c_st_msg[j].ex, tag=f"p2st.s0z_{j}")
    for j in range(4):
        sp_p2st.zero(sp_p2st.ind(s=0, r=st_last_r) * c_st_hp.ex * (pose_p2st.O(j).ex - Z.Ex.atom(pub_st_prev[j])), tag=f"p2st.prev_out{j}")
        sp_p2st.zero(sp_p2st.ind(s=0, r=0) * c_st_hp.ex * (c_st_msg[4 + j].ex - Z.Ex.atom(pub_model_id[j])), tag=f"p2st.prev_mid{j}")
        sp_p2st.zero(sp_p2st.ind(s=1, r=st_last_r) * (pose_p2st.O(j).ex - Z.Ex.atom(pub_st_new[j])), tag=f"p2st.new_out{j}")
        sp_p2st.zero(sp_p2st.ind(s=1, r=0) * (c_st_msg[j].ex - Z.Ex.atom(pub_st_prev[j])), tag=f"p2st.stp{j}")
        sp_p2st.zero(sp_p2st.ind(s=1, r=0) * (c_st_msg[4 + j].ex - Z.Ex.atom(pub_model_id[j])), tag=f"p2st.mid{j}")
        sp_p2st.zero(sp_p2st.ind(s=1, r=1) * (c_st_msg[j].ex - Z.Ex.atom(pub_trace_root[j])), tag=f"p2st.tr{j}")
        sp_p2st.zero(sp_p2st.ind(s=1, r=1) * (c_st_msg[4 + j].ex - Z.Ex.atom(pub_dfa_root[j])), tag=f"p2st.dfa{j}")
    sp_p2st.zero(sp_p2st.ind(s=0, r=3) * c_st_hp.ex * (c_st_msg[3].ex - c_st_nhist.ex), tag="p2st.prev_nhist")
    for j, pa in enumerate((pub_req_dig[0], pub_req_dig[1], pub_vis_dig[0], pub_vis_dig[1], pub_n_req, pub_n_vis, pub_finish, pub_max_tok)):
        sp_p2st.zero(sp_p2st.ind(s=1, r=2) * (c_st_msg[j].ex - Z.Ex.atom(pa)), tag=f"p2st.r2_{j}")
    for j, pa in enumerate((pub_temp, pub_top_p, pub_dfa_act)):
        sp_p2st.zero(sp_p2st.ind(s=1, r=3) * (c_st_msg[j].ex - Z.Ex.atom(pa)), tag=f"p2st.r3_{j}")
    sp_p2st.zero(sp_p2st.ind(s=1, r=3) * (c_st_msg[3].ex - c_st_nnh.ex), tag="p2st.r3_nnh")

    # Stateful DFA state chain on `sp_tok` across `c_dfa_seg = c_vis + c_stop`!
    sp_tok.zero((Z.Ex.const(1) - c_dfa_seg_ex) * c_dfa_st.ex, tag="tok.dfast_zoff")
    sp_tok.zero((Z.Ex.const(1) - c_dfa_seg_ex) * c_dfa_nxt.ex, tag="tok.dfanxt_zoff")
    sp_tok.zero(ind0_t * c_dfa_seg_ex * (c_dfa_st.ex - Z.Ex.atom(pub_dfa_init)), tag="tok.dfast_init0")
    sp_tok.zero(sel_t_step * (Z.Ex.const(1) - c_dfa_seg_ex) * nxt_dfa_seg_ex * (c_dfa_st.on(sp_tok, shift=1) - Z.Ex.atom(pub_dfa_init)), tag="tok.dfast_edge")
    sp_tok.zero(sel_t_step * c_dfa_seg_ex * nxt_dfa_seg_ex * (c_dfa_st.on(sp_tok, shift=1) - c_dfa_nxt.ex), tag="tok.dfast_chain")
    LG.range_check_exact_bits(cir, sp_tok, "tok.dfast", c_dfa_st, dfa_st_tok, env.dfa_state_bits)
    LG.range_check_exact_bits(cir, sp_tok, "tok.dfanxt", c_dfa_nxt, dfa_nxt_tok, env.dfa_state_bits)

    # Stratum boundary scalars derived & verified on `sp_tok` (supports both `n_gen >= 1` AND `max_tokens == 0` / `n_gen == 0`!)
    c_nprompt = sp_tok.col("nprompt", np.full(n_tok_cap, n_prompt, dtype=np.int64), phase=1)
    c_ngen = sp_tok.col("ngen", np.full(n_tok_cap, n_gen, dtype=np.int64), phase=1)
    c_has_gen = sp_tok.col("has_gen", np.full(n_tok_cap, has_gen, dtype=np.uint8), phase=1)
    c_nexec = sp_tok.col("nexec", np.full(n_tok_cap, n_exec, dtype=np.int64), phase=1)
    c_pref_cnt = sp_tok.col("pref_cnt", np.full(n_tok_cap, prefill_cnt, dtype=np.int64), phase=1)
    c_dec_st = sp_tok.col("dec_st", np.full(n_tok_cap, decode_start, dtype=np.int64), phase=1)
    c_dec_cnt = sp_tok.col("dec_cnt", np.full(n_tok_cap, decode_cnt, dtype=np.int64), phase=1)
    for nm_s, cc_s in (
        ("nprompt", c_nprompt), ("ngen", c_ngen), ("has_gen", c_has_gen),
        ("nexec", c_nexec), ("pref_cnt", c_pref_cnt), ("dec_st", c_dec_st), ("dec_cnt", c_dec_cnt),
    ):
        sp_tok.zero(sel_t_step * (cc_s.on(sp_tok, shift=1) - cc_s.ex), tag=f"tok.{nm_s}_const")
    sp_tok.zero(c_has_gen.ex * (c_has_gen.ex - Z.Ex.const(1)), tag="tok.has_gen_bool")
    sp_tok.zero(ind_last_t * (c_nprompt.ex - (c_csys.ex + c_chist.ex + c_creq.ex)), tag="tok.nprompt_eq")
    sp_tok.zero(ind_last_t * (c_ngen.ex - (c_ccot.ex + c_cvis.ex + c_cstop.ex)), tag="tok.ngen_eq")
    sp_tok.zero((Z.Ex.const(1) - c_has_gen.ex) * c_ngen.ex, tag="tok.ngen_z_when_no_gen")
    sp_tok.zero(ind_last_t * (c_nexec.ex - (c_nprompt.ex + c_ngen.ex - c_has_gen.ex)), tag="tok.nexec_eq")
    ng_m1_val = max(0, n_gen - 1)
    c_np_m1 = sp_tok.col("np_m1", np.full(n_tok_cap, n_prompt - 1, dtype=np.int64), phase=1)
    c_ng_m1 = sp_tok.col("ng_m1", np.full(n_tok_cap, ng_m1_val, dtype=np.int64), phase=1)
    sp_tok.zero(c_np_m1.ex - (c_nprompt.ex - Z.Ex.const(1)), tag="tok.np_ge1")
    sp_tok.zero(c_has_gen.ex * (c_ng_m1.ex - (c_ngen.ex - Z.Ex.const(1))), tag="tok.ng_ge1")
    sp_tok.zero((Z.Ex.const(1) - c_has_gen.ex) * c_ng_m1.ex, tag="tok.ngm1_zoff")
    LG.range_check(cir, sp_tok, "tok.npm1", c_np_m1, np.full(n_tok_cap, n_prompt - 1, dtype=np.int64), LG.N_LIMBS_U21)
    LG.range_check(cir, sp_tok, "tok.ngm1", c_ng_m1, np.full(n_tok_cap, ng_m1_val, dtype=np.int64), LG.N_LIMBS_U21)
    sp_tok.zero(c_pref_cnt.ex - c_nprompt.ex, tag="tok.pref_cnt_eq")
    sp_tok.zero(c_dec_st.ex - c_np_m1.ex, tag="tok.dec_st_eq")
    sp_tok.zero(c_dec_cnt.ex - (c_ngen.ex + (Z.Ex.const(1) - c_has_gen.ex)), tag="tok.dec_cnt_eq")
    # Verifier-enforced relation invariant `n_exec <= t_pad` (`0 <= t_pad - n_exec`)!
    nx_cap_arr = np.full(n_tok_cap, env.t_pad - n_exec, dtype=np.int64)
    c_nx_cap = sp_tok.col("nexec_cap_sl", nx_cap_arr, phase=1)
    sp_tok.zero(c_nx_cap.ex - (Z.Ex.const(env.t_pad) - c_nexec.ex), tag="tok.nexec_le_tpad")
    LG.range_check_exact_bits(
        cir, sp_tok, "tok.nxcap", c_nx_cap, nx_cap_arr, max(env.tok_bits, env.t_pad.bit_length()),
    )

    # Phase-10 PublicHorner for `req_tokens` & `vis_tokens` + RLC for hidden `sys_tokens` against `p2cfg` blocks `5..`!
    v_acc_req = cir.vec("tok.acc_req", sp_tok.nv, n_tok_cap, phase=10, tail=0); v_acc_req.is_ext = True
    v_acc_vis = cir.vec("tok.acc_vis", sp_tok.nv, n_tok_cap, phase=10, tail=0); v_acc_vis.is_ext = True
    v_tpow = LG.add_pow_vec(cir, "tok.pow_sys", sp_tok.nv, n_tok_cap, ch_tok)
    v_sys_rlc = cir.vec("tok.sys_rlc", 6, 1, phase=10, tail=0); v_sys_rlc.is_ext = True

    ex_ar, ex_arn = Z.Ex.atom(Z.View(v_acc_req)), Z.Ex.atom(Z.View(v_acc_req, shift=1))
    ex_av, ex_avn = Z.Ex.atom(Z.View(v_acc_vis)), Z.Ex.atom(Z.View(v_acc_vis, shift=1))
    ex_rtok = Z.Ex.atom(ch_tok)
    sp_tok.zero(ind0_t * ex_ar, tag="tok.ar_init")
    sp_tok.zero(ind0_t * ex_av, tag="tok.av_init")
    sp_tok.zero(sel_t_step * (ex_arn - ex_ar - c_req.ex * (ex_ar * (ex_rtok - Z.Ex.const(1)) + c_tok.ex)), tag="tok.ar_step")
    sp_tok.zero(sel_t_step * (ex_avn - ex_av - c_vis.ex * (ex_av * (ex_rtok - Z.Ex.const(1)) + c_tok.ex)), tag="tok.av_step")
    sp_tok.zero(ind_last_t * (ex_ar - Z.Ex.atom(ph_req)), tag="tok.ar_pub")
    sp_tok.zero(ind_last_t * (ex_av - Z.Ex.atom(ph_vis)), tag="tok.av_pub")

    cir.sumzero(
        sp_tok.nv,
        sp_tok.sel() * (c_sys.ex * Z.Ex.atom(Z.View(v_tpow)) * (c_tok.ex + Z.Ex.const(1))
                        - ind0_t * Z.Ex.atom(Z.View(v_sys_rlc, varmap=sp_tok.vars("t")[:6]))),
        eq_vars=(), tag="tok.sys_rlc_lhs",
    )
    v_cfg_bpow = cir.vec("cfg.bpow", sp_cfg.nv, sp_cfg.content, phase=10, tail=0); v_cfg_bpow.is_ext = True
    ex_bpow, ex_bpn = Z.Ex.atom(Z.View(v_cfg_bpow)), Z.Ex.atom(Z.View(v_cfg_bpow, shift=1))
    ex_rt8 = ex_rtok
    for _ in range(3):
        ex_rt8 = ex_rt8 * ex_rt8
    sp_cfg.zero(sp_cfg.ind(r=0) * (ex_bpow - Z.Ex.const(1)), tag="cfg.bp_init")
    if menv.sys_blocks > 1:
        sp_cfg.zero(sp_cfg.lt("r", menv.sys_blocks - 1) * (ex_bpn - ex_rt8 * ex_bpow), tag="cfg.bp_step")
    sp_cfg.zero((sp_cfg.sel() - sp_cfg.lt("r", menv.sys_blocks)) * ex_bpow, tag="cfg.bp_zoff")
    ch_tp = [Z.Ex.const(1)]
    for _j in range(1, 8):
        ch_tp.append(ch_tp[-1] * ex_rtok)
    cfg_sys_fold = sum((ch_tp[j] * c_cfg_msg[j].on(sp_cfg, shift=5) for j in range(8)), Z.Ex.const(0))
    cir.sumzero(
        sp_cfg.nv,
        sp_cfg.sel() * sp_cfg.lt("r", menv.sys_blocks) * (
            ex_bpow * cfg_sys_fold
            - sp_cfg.ind(r=0) * Z.Ex.atom(Z.View(v_sys_rlc, varmap=list(range(min(6, sp_cfg.nv))) + [("const", 0)] * max(0, 6 - sp_cfg.nv)))
        ),
        eq_vars=(), tag="tok.sys_rlc_rhs",
    )

    # RLC for `is_hist` (`s=0` of `p2st`) & `is_nh = is_hist + is_req + is_cot + is_vis + is_stop` (`s=1` of `p2st`)!
    # Every Phase-10 scalar vector uses live hypercube `varmap`s (never all-const) to satisfy Relation 2 v2 `E_NONCANONICAL`!
    st_rlc_nb = max(6, sp_p2st.nv)
    st_stride = 1 << sp_p2st.axes[1][1]
    v_pow_nsys = cir.vec("tok.pow_nsys", st_rlc_nb, st_stride + 1, phase=10, tail=0); v_pow_nsys.is_ext = True
    v_hist0_rlc = cir.vec("tok.hist0_rlc", st_rlc_nb, 1, phase=10, tail=0); v_hist0_rlc.is_ext = True
    v_nh_rlc = cir.vec("tok.nh_rlc", st_rlc_nb, st_stride + 1, phase=10, tail=0); v_nh_rlc.is_ext = True

    tok_vmap_st = sp_tok.vars("t")[:min(st_rlc_nb, sp_tok.nv)] + [("const", 0)] * max(0, st_rlc_nb - sp_tok.nv)
    p2st_vmap = list(range(sp_p2st.nv)) + [("const", 0)] * max(0, st_rlc_nb - sp_p2st.nv)

    cir.sumzero(
        sp_tok.nv,
        sp_tok.sel() * (c_fps.ex * Z.Ex.atom(Z.View(v_tpow)) - ind0_t * Z.Ex.atom(Z.View(v_pow_nsys, varmap=tok_vmap_st))),
        eq_vars=(), tag="tok.pow_nsys_eq",
    )
    cir.zero(
        st_rlc_nb,
        Z.Ex.atom(Z.SelLt(list(range(st_rlc_nb)), 1)) * (
            Z.Ex.atom(Z.View(v_pow_nsys, shift=st_stride)) - Z.Ex.atom(Z.View(v_pow_nsys))
        ),
        tag="tok.pow_nsys_rep",
    )
    cir.sumzero(
        sp_tok.nv,
        sp_tok.sel() * (
            c_hist.ex * Z.Ex.atom(Z.View(v_tpow)) * (c_tok.ex + Z.Ex.const(1))
            - ind0_t * Z.Ex.atom(Z.View(v_hist0_rlc, varmap=tok_vmap_st))
        ),
        eq_vars=(), tag="tok.hist_rlc_lhs",
    )
    c_nh_ex = c_hist.ex + c_req.ex + c_cot.ex + c_vis.ex + c_stop.ex
    cir.sumzero(
        sp_tok.nv,
        sp_tok.sel() * (
            c_nh_ex * Z.Ex.atom(Z.View(v_tpow)) * (c_tok.ex + Z.Ex.const(1))
            - ind0_t * Z.Ex.atom(Z.View(v_nh_rlc, varmap=tok_vmap_st))
        ),
        eq_vars=(), tag="tok.nh_rlc_lhs",
    )
    cir.zero(
        st_rlc_nb,
        Z.Ex.atom(Z.SelLt(list(range(st_rlc_nb)), 1)) * (
            Z.Ex.atom(Z.View(v_nh_rlc, shift=st_stride)) - Z.Ex.atom(Z.View(v_nh_rlc))
        ),
        tag="tok.nh_rlc_rep",
    )

    v_st_bpow = cir.vec("p2st.bpow", sp_p2st.nv, sp_p2st.content, phase=10, tail=0); v_st_bpow.is_ext = True
    ex_stbp, ex_stbpn = Z.Ex.atom(Z.View(v_st_bpow)), Z.Ex.atom(Z.View(v_st_bpow, shift=1))
    sp_p2st.zero(sp_p2st.ind(r=0) * (ex_stbp - Z.Ex.atom(Z.View(v_pow_nsys, varmap=p2st_vmap))), tag="p2st.bp_init")
    if hb > 1:
        sp_p2st.zero(sp_p2st.lt("r", hb - 1) * (ex_stbpn - ex_rt8 * ex_stbp), tag="p2st.bp_step")
    sp_p2st.zero((sp_p2st.sel() - sp_p2st.lt("r", hb)) * ex_stbp, tag="p2st.bp_zoff")
    st_hist_fold = sum((ch_tp[j] * c_st_msg[j].on(sp_p2st, shift=4) for j in range(8)), Z.Ex.const(0))
    cir.sumzero(
        sp_p2st.nv,
        sp_p2st.sel() * sp_p2st.lt("r", hb) * sp_p2st.ind(s=0) * (
            ex_stbp * st_hist_fold - sp_p2st.ind(s=0, r=0) * Z.Ex.atom(Z.View(v_hist0_rlc, varmap=p2st_vmap))
        ),
        eq_vars=(), tag="tok.hist_rlc_rhs",
    )
    cir.sumzero(
        sp_p2st.nv,
        sp_p2st.sel() * sp_p2st.lt("r", hb) * sp_p2st.ind(s=1) * (
            ex_stbp * st_hist_fold - sp_p2st.ind(s=1, r=0) * Z.Ex.atom(Z.View(v_nh_rlc, varmap=p2st_vmap))
        ),
        eq_vars=(), tag="tok.nh_rlc_rhs",
    )

    # Register `tok_all`, `tok_gen`, & `tok_vis` blinded lookup tables over `sp_tok`.
    # CRITICAL ZK-TAIL INVARIANT (`folded_engine._freeze_vec_compact` line 286): EVERY position
    # `[n_tok_cap .. full_t_len)` (`tail_start = v.content = n_tok_cap`) carries random Fp3 ZK tail
    # masks! Set `o[n_tok_cap:] = (1 << 30) - 1` so `mult[n_tok_cap:]` is IDENTICALLY ZERO, and route
    # inactive dummy queries strictly to deterministic padding row `n_tok_cap - 1 < n_tok_cap`!
    full_t_len = 1 << env.tok_bits
    def _pad_t(a):
        o = np.full(full_t_len, (1 << 30) - 1, dtype=np.int64)
        o[:n_tok_cap] = a
        return o

    tvmap = list(range(sp_tok.nv))
    # CRITICAL DEGREE-1 LINEAR VERIFIER-ENFORCED CONTENT SELECTOR (`SelLt(tvmap, n_tok_cap)`):
    # Appended as an explicit linear column (`1` on `[0, n_tok_cap)`, `0` on `[n_tok_cap, 2^tok_bits)`)
    # matched against `Z.Ex.const(1)` on every query so blinding rows `[n_tok_cap..)` can NEVER match!
    sel_tc = Z.Ex.atom(Z.SelLt(tvmap, n_tok_cap))
    tc_vals = np.zeros(full_t_len, dtype=np.int64)
    tc_vals[:n_tok_cap] = 1

    lk_tall = cir.lookups["tok_all"] = Z.Lookup("tok_all")
    lk_tall.table = (
        sp_tok.nv + 1,
        [
            Z.Ex.atom(Z.IndexP(tvmap, 1)),
            Z.Ex.atom(Z.View(c_tok.vec, varmap=tvmap)),
            Z.Ex.const(1) - Z.Ex.atom(Z.View(c_pad.vec, varmap=tvmap)),
            sel_tc,
        ],
    )
    lk_tall.table_vals = [np.arange(full_t_len, dtype=np.int64), _pad_t(tok_arr), _pad_t(1 - is_pad), tc_vals]
    lk_tall.mult = cir.vec("mult:tok_all", sp_tok.nv + 1, 1 << (sp_tok.nv + 1), phase=1, tail=0); lk_tall.mult.is_ext = True; lk_tall.blind_double = True

    lk_tgen = cir.lookups["tok_gen"] = Z.Lookup("tok_gen")
    lk_tgen.table = (
        sp_tok.nv + 1,
        [
            Z.Ex.atom(Z.IndexP(tvmap, 1)),
            Z.Ex.atom(Z.View(c_tok.vec, varmap=tvmap)),
            Z.Ex.atom(Z.View(c_cot.vec, varmap=tvmap)) + Z.Ex.atom(Z.View(c_vis.vec, varmap=tvmap)) + Z.Ex.atom(Z.View(c_stop.vec, varmap=tvmap)),
            sel_tc,
        ],
    )
    lk_tgen.table_vals = [np.arange(full_t_len, dtype=np.int64), _pad_t(tok_arr), _pad_t(is_cot + is_vis + is_stop), tc_vals]
    lk_tgen.mult = cir.vec("mult:tok_gen", sp_tok.nv + 1, 1 << (sp_tok.nv + 1), phase=1, tail=0); lk_tgen.mult.is_ext = True; lk_tgen.blind_double = True

    lk_tvis = cir.lookups["tok_vis"] = Z.Lookup("tok_vis")
    lk_tvis.table = (
        sp_tok.nv + 1,
        [
            Z.Ex.atom(Z.View(c_cdfa.vec, varmap=tvmap)),
            Z.Ex.atom(Z.View(c_tok.vec, varmap=tvmap)),
            Z.Ex.atom(Z.View(c_vis.vec, varmap=tvmap)),
            Z.Ex.atom(Z.View(c_dfa_st.vec, varmap=tvmap)),
            Z.Ex.atom(Z.View(c_dfa_nxt.vec, varmap=tvmap)),
            sel_tc,
        ],
    )
    lk_tvis.table_vals = [_pad_t(cnt_dfa), _pad_t(tok_arr), _pad_t(is_dfa_seg), _pad_t(dfa_st_tok), _pad_t(dfa_nxt_tok), tc_vals]
    lk_tvis.mult = cir.vec("mult:tok_vis", sp_tok.nv + 1, 1 << (sp_tok.nv + 1), phase=1, tail=0); lk_tvis.mult.is_ext = True; lk_tvis.blind_double = True

    tok_bounds = {
        "prefill_cnt": prefill_cnt, "decode_start": decode_start, "decode_cnt": decode_cnt, "n_exec": n_exec, "n_gen": n_gen,
        "c_pref_cnt": c_pref_cnt, "c_dec_st": c_dec_st, "c_dec_cnt": c_dec_cnt, "c_nexec": c_nexec, "c_ngen": c_ngen, "c_nprompt": c_nprompt,
    }

    # =========================================================================
    # 2. `sp_emb`: 100% Position-by-Position Input Embedding Weld (`State(t, 0).h_in == embed_tokens[tok[t]]`)
    # =========================================================================
    m_emb = env.m_emb
    if m_emb != env.t_pad:
        raise ValueError(f"m_emb={m_emb} must equal t_pad={env.t_pad} for 100% position-by-position EMB binding")
    se_bits = LG.safe_bits(m_emb, min_bits=6)
    sp_e = ctx.space("emb.slot", [("s", se_bits)], padded=False, content=m_emb)
    se_vars = sp_e.vars("s")
    v_ae = LG.add_pow_vec(cir, "emb.alpha_s", se_bits, m_emb, ch_gemm)

    c_e_nl = sp_e.col("nl", np.full(m_emb, g.n_layers, dtype=np.int64), phase=1)
    c_e_ebase = sp_e.col("ebase", np.full(m_emb, g.embed_base, dtype=np.int64), phase=1)
    c_e_eemb = sp_e.col("eemb", np.full(m_emb, g.e_emb_biased, dtype=np.int64), phase=1)
    c_e_nexec = sp_e.col("nexec", np.full(m_emb, n_exec, dtype=np.int64), phase=1)
    LG.bind_scalar_from_space(cir, dst_sp=sp_e, dst_col=c_e_nl, src_vec=c_cfg_msg[0].vec, src_offset=0, tag="emb.cfg_nl")
    LG.bind_scalar_from_space(cir, dst_sp=sp_e, dst_col=c_e_ebase, src_vec=c_cfg_msg[4].vec, src_offset=2, tag="emb.cfg_ebase")
    LG.bind_scalar_from_space(cir, dst_sp=sp_e, dst_col=c_e_eemb, src_vec=c_cfg_msg[3].vec, src_offset=3, tag="emb.cfg_eemb")
    LG.bind_scalar_from_space(cir, dst_sp=sp_e, dst_col=c_e_nexec, src_vec=c_nexec.vec, src_offset=0, tag="emb.nexec")

    ss4 = np.array(stmt.spot_seed_fp4(), dtype=np.uint64)
    s_grid = np.arange(m_emb, dtype=np.int64)
    e_is_act = (s_grid < n_exec).astype(np.uint8)
    e_act_sl = np.where(e_is_act == 1, n_exec - 1 - s_grid, s_grid - n_exec).astype(np.int64)
    s_idx_ex = Z.Ex.atom(Z.IndexP(se_vars, 1))
    c_e_act = sp_e.col("is_act", e_is_act, phase=1)
    c_e_act_sl = sp_e.col("act_sl", e_act_sl, phase=1)
    c_et = sp_e.col("t", wit.emb_t, phase=1)
    c_etok = sp_e.col("tok", wit.emb_tok, phase=1)
    sp_e.zero(c_e_act.ex * (c_e_act.ex - Z.Ex.const(1)), tag="emb.act_bool")
    sp_e.zero(
        c_e_act_sl.ex - (
            c_e_act.ex * (c_e_nexec.ex - Z.Ex.const(1) - s_idx_ex)
            + (Z.Ex.const(1) - c_e_act.ex) * (s_idx_ex - c_e_nexec.ex)
        ),
        tag="emb.act_bidir",
    )
    LG.range_check_exact_bits(cir, sp_e, "emb.act_sl", c_e_act_sl, e_act_sl, max(env.tok_bits, se_bits))
    sp_e.zero(c_et.ex - c_e_act.ex * s_idx_ex, tag="emb.t_eq")
    cir.lookup("tok_all", sp_e.nv, [c_et.ex, c_etok.ex, Z.Ex.const(1), Z.Ex.const(1)], sel=sp_e.sel(),
               vals=[wit.emb_t, wit.emb_tok, np.ones(m_emb, dtype=np.int64), np.ones(m_emb, dtype=np.int64)],
               sel_vals=np.ones(m_emb, dtype=np.int64))

    est_msgs = np.stack([
        FTC.encode_state_leaf_words_batch(
            env, np.array([o["leaf_idx"]]), np.array([o["t"]]), np.array([0]),
            o["h_in"][None, :].astype(np.int16), o["h_mid"][None, :].astype(np.int16), o["o_attn"][None, :].astype(np.int16),
            np.array([o["ehin_b"]]), np.array([o["ehmid_b"]]), np.array([o["eo_b"]]),
            n_exec, g.n_layers, o["salt"][None, :],
        )[0].reshape(env.n_state_blocks, 8)
        for o in wit.emb_st_open
    ], axis=0)
    erow_msgs = FMC.encode_vocab_row_words_batch(
        menv, np.stack([o["row"].astype(np.int16) for o in wit.emb_row_open]),
        np.array([o["leaf_idx"] for o in wit.emb_row_open], dtype=np.int64),
        np.array([o["tok_id"] for o in wit.emb_row_open], dtype=np.int64),
        g.e_emb_biased, np.stack([o["salt"] for o in wit.emb_row_open]),
    ).reshape(m_emb, menv.n_row_blocks, 8)

    sp_p2est, _, c_est_msg, _, c_est_iacc, est_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "emb.p2st", n_items=m_emb, n_sponge_blocks=env.n_state_blocks, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_trace_root, msg_words_3d=est_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.emb_st_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.emb_st_open]),
        domain_sponge=FTC.DOM_TR_STATE, fixed_top_bits=(0, 0), min_s_bits=se_bits, B=p2_B,
    )
    sp_p2er, _, c_er_msg, _, c_er_iacc, er_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "emb.p2row", n_items=m_emb, n_sponge_blocks=menv.n_row_blocks, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=erow_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.emb_row_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.emb_row_open]),
        domain_sponge=FMC.DOM_EMB, min_s_bits=se_bits, B=p2_B,
    )
    st_hdr_r = 3 * n_vw
    exp_est_idx = c_et.ex * (c_e_nl.ex + Z.Ex.const(1))
    exp_er_idx = c_e_ebase.ex + c_etok.ex
    sp_e.zero(_view_p2_hdr(c_est_iacc, sp_p2est, est_ml, se_vars) - exp_est_idx, tag="emb.st_iacc")
    sp_e.zero(_view_p2_hdr(c_est_msg[0], sp_p2est, st_hdr_r, se_vars) - exp_est_idx, tag="emb.st_h0")
    sp_e.zero(_view_p2_hdr(c_est_msg[1], sp_p2est, st_hdr_r, se_vars) - c_et.ex, tag="emb.st_t")
    sp_e.zero(_view_p2_hdr(c_est_msg[2], sp_p2est, st_hdr_r, se_vars), tag="emb.st_l0")
    sp_e.zero(_view_p2_hdr(c_est_msg[3], sp_p2est, st_hdr_r, se_vars) - c_e_eemb.ex, tag="emb.st_eemb")

    sp_e.zero(_view_p2_hdr(c_er_iacc, sp_p2er, er_ml, se_vars) - exp_er_idx, tag="emb.er_iacc")
    sp_e.zero(_view_p2_hdr(c_er_msg[0], sp_p2er, n_vw, se_vars) - exp_er_idx, tag="emb.er_h0")
    sp_e.zero(_view_p2_hdr(c_er_msg[1], sp_p2er, n_vw, se_vars) - c_etok.ex, tag="emb.er_tok")
    sp_e.zero(_view_p2_hdr(c_er_msg[2], sp_p2er, n_vw, se_vars) - c_e_eemb.ex, tag="emb.er_eemb")

    # Exact vector equality `State(t, 0).h_in == embed_tokens[tok[t]]` across all `k_tile` coords!
    sp_ev = ctx.space("emb.vec", [("s", se_bits), ("k", k_bits)], padded=False, content=m_emb * kt)
    emb_2d = np.stack([o["h_in"] for o in wit.emb_st_open])
    c_ev, _, _ = LG.add_signed_i14_col(cir, sp_ev, "v", emb_2d.reshape(-1))
    fill_emb_st = LG.bind_packed_i15_to_sponge(
        cir, tag="emb.rlc_st", n_items=m_emb, sp_vec=sp_ev, c_val=c_ev,
        sp_p2=sp_p2est, c_p2_msg=c_est_msg, r_blk_offset=0, n_blk=n_vw,
        v_alpha_item=v_ae, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=est_msgs[:, 0:n_vw, :],
    )
    fill_emb_row = LG.bind_packed_i15_to_sponge(
        cir, tag="emb.rlc_row", n_items=m_emb, sp_vec=sp_ev, c_val=c_ev,
        sp_p2=sp_p2er, c_p2_msg=c_er_msg, r_blk_offset=0, n_blk=n_vw,
        v_alpha_item=v_ae, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=erow_msgs[:, 0:n_vw, :],
    )

    # =========================================================================
    # 3 & 4. Compile Welded Attention Sublayer (`sp_attn_sub`) & unified FFN Sublayer (`sp_ffn_sub`)
    # =========================================================================
    fill_attn_p10 = LA.compile_attn_sublayer(
        ctx, cir, env=env, stmt=stmt, wit=wit,
        pub_model_id=pub_model_id, pub_trace_root=pub_trace_root, pub_spot_seed=pub_spot_seed,
        cfg_cols=c_cfg_msg, tok_bounds=tok_bounds,
        v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_gemm=ch_gemm, ch_lane=ch_lane, p2_B=p2_B,
    )
    fill_mlp_p10 = MOE.compile_unified_moe_sublayer(
        ctx, cir, env=env, stmt=stmt, mc=wit.unified["mc"], trace=wit.unified["trace"],
        pub_model_id=pub_model_id, pub_trace_root=pub_trace_root, pub_spot_seed=pub_spot_seed,
        cfg_cols=c_cfg_msg, tok_bounds=tok_bounds,
        v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_gemm=ch_gemm, ch_lane=ch_lane, p2_B=p2_B,
        claim_override=wit.unified.get("claim_override"),
    )

    # =========================================================================
    # 5. `sp_gen_out`: Terminal `State(gen_start + g - 1, L)` -> `final_norm` -> `lm_head[gen_tok]` + DFA!
    # =========================================================================
    m_gen = env.m_gen
    sg_bits = LG.safe_bits(m_gen, min_bits=6)
    sp_g = ctx.space("gen.slot", [("s", sg_bits)], padded=False, content=m_gen)
    sg_vars = sp_g.vars("s")
    v_ag = LG.add_pow_vec(cir, "gen.alpha_s", sg_bits, m_gen, ch_gemm)

    c_g_nl = sp_g.col("nl", np.full(m_gen, g.n_layers, dtype=np.int64), phase=1)
    c_g_dm = sp_g.col("dm", np.full(m_gen, g.d_model, dtype=np.int64), phase=1)
    c_g_nbase = sp_g.col("nbase", np.full(m_gen, g.norm_base, dtype=np.int64), phase=1)
    c_g_lmbase = sp_g.col("lmbase", np.full(m_gen, g.lm_head_base, dtype=np.int64), phase=1)
    c_g_nprompt = sp_g.col("nprompt", np.full(m_gen, n_prompt, dtype=np.int64), phase=1)
    c_g_deccnt = sp_g.col("deccnt", np.full(m_gen, decode_cnt, dtype=np.int64), phase=1)
    c_g_has_gen = sp_g.col("has_gen", np.full(m_gen, has_gen, dtype=np.uint8), phase=1)
    LG.bind_scalar_from_space(cir, dst_sp=sp_g, dst_col=c_g_nl, src_vec=c_cfg_msg[0].vec, src_offset=0, tag="gen.cfg_nl")
    LG.bind_scalar_from_space(cir, dst_sp=sp_g, dst_col=c_g_dm, src_vec=c_cfg_msg[1].vec, src_offset=0, tag="gen.cfg_dm")
    LG.bind_scalar_from_space(cir, dst_sp=sp_g, dst_col=c_g_nbase, src_vec=c_cfg_msg[2].vec, src_offset=2, tag="gen.cfg_nbase")
    LG.bind_scalar_from_space(cir, dst_sp=sp_g, dst_col=c_g_lmbase, src_vec=c_cfg_msg[5].vec, src_offset=2, tag="gen.cfg_lmbase")
    LG.bind_scalar_from_space(cir, dst_sp=sp_g, dst_col=c_g_nprompt, src_vec=c_nprompt.vec, src_offset=0, tag="gen.nprompt")
    LG.bind_scalar_from_space(cir, dst_sp=sp_g, dst_col=c_g_deccnt, src_vec=c_dec_cnt.vec, src_offset=0, tag="gen.deccnt")
    LG.bind_scalar_from_space(cir, dst_sp=sp_g, dst_col=c_g_has_gen, src_vec=c_has_gen.vec, src_offset=0, tag="gen.has_gen")

    sp_gdrw, c_gd_slo, c_gd_modn = LG.add_seed_mod_draws(
        ctx, name="gen.drw", n_draws=m_gen, spot_seed_pub_atoms=pub_spot_seed, spot_seed_vals=ss4,
        mod_n_1d=wit.gen_draw_modn, domain_draw=FTC.DRAW_DOM_GEN, min_s_bits=sg_bits, B=p2_B,
    )
    gd_r0 = [("const", 0), ("const", 0)]
    c_gg = sp_g.col("g_idx", wit.gen_g_idx, phase=1)
    c_gstep = sp_g.col("step", np.array([o["gen_step"] for o in wit.gen_open], dtype=np.int64), phase=1)
    c_gtok = sp_g.col("tok", np.array([o["gen_tok"] for o in wit.gen_open], dtype=np.int64), phase=1)
    c_glog = sp_g.col("logit", np.array([o["logit_q8"] for o in wit.gen_open], dtype=np.int64), phase=1)

    nogen_dummy_row = n_tok_cap - 1
    g_lk_step = np.where(has_gen == 1, np.array([o["gen_step"] for o in wit.gen_open], dtype=np.int64), nogen_dummy_row)
    c_g_lkstep = sp_g.col("lk_step", g_lk_step, phase=1)
    sp_g.zero(Z.Ex.atom(Z.View(c_gd_modn.vec, varmap=gd_r0 + sg_vars)) - c_g_deccnt.ex, tag="gen.mn")
    sp_g.zero(c_gg.ex - Z.Ex.atom(Z.View(c_gd_slo.vec, varmap=gd_r0 + sg_vars)), tag="gen.g_eq")
    sp_g.zero(c_gstep.ex - (c_g_nprompt.ex + c_gg.ex), tag="gen.step_eq")
    sp_g.zero(c_g_lkstep.ex - (c_g_has_gen.ex * c_gstep.ex + (Z.Ex.const(1) - c_g_has_gen.ex) * Z.Ex.const(nogen_dummy_row)), tag="gen.lkstep_eq")
    sp_g.zero((Z.Ex.const(1) - c_g_has_gen.ex) * c_gtok.ex, tag="gen.gtok_z_nogen")
    cir.lookup("tok_gen", sp_g.nv, [c_g_lkstep.ex, c_gtok.ex, c_g_has_gen.ex, Z.Ex.const(1)],
               sel=sp_g.sel(),
               vals=[g_lk_step, np.array([o["gen_tok"] if has_gen else 0 for o in wit.gen_open], dtype=np.int64),
                     np.full(m_gen, has_gen, dtype=np.int64), np.ones(m_gen, dtype=np.int64)],
               sel_vals=np.ones(m_gen, dtype=np.int64))

    # Open `Gen(g)` from Quadrant `(1, 1)`, `State(gen_step - 1, L)` from Quadrant `(0, 0)`,
    # `final_norm` (`norm_leaf[2*L]`), & `lm_head[gen_tok]` from `model_id`!
    gen_msgs = FTC.encode_gen_leaf_words_batch(
        np.array([o["leaf_idx"] for o in wit.gen_open], dtype=np.int64),
        np.array([o["g"] for o in wit.gen_open], dtype=np.int64),
        np.array([o["gen_step"] for o in wit.gen_open], dtype=np.int64),
        np.array([o["gen_tok"] for o in wit.gen_open], dtype=np.int64),
        np.array([o["logit_q8"] for o in wit.gen_open], dtype=np.int64),
        np.stack([o["salt"] for o in wit.gen_open]),
    ).reshape(m_gen, 2, 8)
    gst_msgs = np.stack([
        FTC.encode_state_leaf_words_batch(
            env, np.array([o["leaf_idx"]]), np.array([o["t"]]), np.array([o["l"]]),
            o["h_in"][None, :].astype(np.int16), o["h_mid"][None, :].astype(np.int16), o["o_attn"][None, :].astype(np.int16),
            np.array([o["ehin_b"]]), np.array([o["ehmid_b"]]), np.array([o["eo_b"]]),
            n_exec, g.n_layers, o["salt"][None, :],
        )[0].reshape(env.n_state_blocks, 8)
        for o in wit.gen_st_fin_open
    ], axis=0)
    fn_o = wit.gen_fnorm_open
    fn_msg = FMC.encode_norm_leaf_words(
        menv, fn_o["leaf_idx"], g.n_layers, 2, fn_o["gamma_main"].astype(np.int16), fn_o["e_x_biased"],
        fn_o["q_gamma"].astype(np.int16), fn_o["k_gamma"].astype(np.int16),
        0, fn_o["e_q_biased"], fn_o["e_k_biased"], fn_o["salt"],
    ).reshape(1, menv.n_norm_blocks, 8)
    fn_msgs = np.repeat(fn_msg, m_gen, axis=0)
    lm_msgs = FMC.encode_vocab_row_words_batch(
        menv, np.stack([o["row"].astype(np.int16) for o in wit.gen_lm_open]),
        np.array([o["leaf_idx"] for o in wit.gen_lm_open], dtype=np.int64),
        np.array([o["tok_id"] for o in wit.gen_lm_open], dtype=np.int64),
        g.e_lm_biased, np.stack([o["salt"] for o in wit.gen_lm_open]),
    ).reshape(m_gen, menv.n_row_blocks, 8)

    sp_p2g, _, c_gm_msg, _, c_gm_iacc, gm_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "gen.p2g", n_items=m_gen, n_sponge_blocks=2, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_trace_root, msg_words_3d=gen_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.gen_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.gen_open]),
        domain_sponge=FTC.DOM_TR_GEN, fixed_top_bits=(1, 1, 1), min_s_bits=sg_bits, B=p2_B,
    )
    sp_p2gst, _, c_gst_msg, _, c_gst_iacc, gst_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "gen.p2st", n_items=m_gen, n_sponge_blocks=env.n_state_blocks, tree_depth=env.trace_tree_depth,
        root_pub_atoms=pub_trace_root, msg_words_3d=gst_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.gen_st_fin_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.gen_st_fin_open]),
        domain_sponge=FTC.DOM_TR_STATE, fixed_top_bits=(0, 0), min_s_bits=sg_bits, B=p2_B,
    )
    sp_p2fn, _, c_fn_msg, _, c_fn_iacc, fn_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "gen.p2fn", n_items=m_gen, n_sponge_blocks=menv.n_norm_blocks, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=fn_msgs,
        siblings_3d=np.repeat(fn_o["siblings"][None, :, :], m_gen, axis=0),
        dir_bits_2d=np.repeat(fn_o["dir_bits"][None, :], m_gen, axis=0),
        domain_sponge=FMC.DOM_NORM, min_s_bits=sg_bits, B=p2_B,
    )
    sp_p2lm, _, c_lm_msg, _, c_lm_iacc, lm_ml = P2M.add_sponge_merkle_openings_region(
        ctx, "gen.p2lm", n_items=m_gen, n_sponge_blocks=menv.n_row_blocks, tree_depth=menv.weight_tree_depth,
        root_pub_atoms=pub_model_id, msg_words_3d=lm_msgs,
        siblings_3d=np.stack([o["siblings"] for o in wit.gen_lm_open]),
        dir_bits_2d=np.stack([o["dir_bits"] for o in wit.gen_lm_open]),
        domain_sponge=FMC.DOM_LM, min_s_bits=sg_bits, B=p2_B,
    )

    exp_g_idx = Z.Ex.const((3 * quarter + (quarter // 2)) % P) + c_gg.ex
    exp_gst_idx = (c_gstep.ex - Z.Ex.const(1)) * (c_g_nl.ex + Z.Ex.const(1)) + c_g_nl.ex
    exp_fn_idx = c_g_nbase.ex + Z.Ex.const(2) * c_g_nl.ex
    exp_lm_idx = c_g_lmbase.ex + c_gtok.ex
    nrm_hdr_r = n_vw + (menv.n_qk_words // 8)

    sp_g.zero(_view_p2_hdr(c_gm_iacc, sp_p2g, gm_ml, sg_vars) - exp_g_idx, tag="gen.g_iacc")
    sp_g.zero(_view_p2_hdr(c_gm_msg[0], sp_p2g, 0, sg_vars) - exp_g_idx, tag="gen.g_h0")
    sp_g.zero(_view_p2_hdr(c_gm_msg[1], sp_p2g, 0, sg_vars) - c_gg.ex, tag="gen.g_h1")
    sp_g.zero(_view_p2_hdr(c_gm_msg[2], sp_p2g, 0, sg_vars) - c_gstep.ex, tag="gen.g_step")
    sp_g.zero(_view_p2_hdr(c_gm_msg[3], sp_p2g, 0, sg_vars) - c_gtok.ex, tag="gen.g_tok")
    sp_g.zero(_view_p2_hdr(c_gm_msg[4], sp_p2g, 0, sg_vars) - (c_glog.ex + Z.Ex.const(FTC.YOBS_BIAS % P)), tag="gen.g_log")

    sp_g.zero(_view_p2_hdr(c_gst_iacc, sp_p2gst, gst_ml, sg_vars) - exp_gst_idx, tag="gen.st_iacc")
    sp_g.zero(_view_p2_hdr(c_gst_msg[0], sp_p2gst, st_hdr_r, sg_vars) - exp_gst_idx, tag="gen.st_h0")
    sp_g.zero(_view_p2_hdr(c_gst_msg[1], sp_p2gst, st_hdr_r, sg_vars) - (c_gstep.ex - Z.Ex.const(1)), tag="gen.st_t")
    sp_g.zero(_view_p2_hdr(c_gst_msg[2], sp_p2gst, st_hdr_r, sg_vars) - c_g_nl.ex, tag="gen.st_lL")

    sp_g.zero(_view_p2_hdr(c_fn_iacc, sp_p2fn, fn_ml, sg_vars) - exp_fn_idx, tag="gen.fn_iacc")
    sp_g.zero(_view_p2_hdr(c_fn_msg[0], sp_p2fn, nrm_hdr_r, sg_vars) - exp_fn_idx, tag="gen.fn_h0")
    sp_g.zero(_view_p2_hdr(c_fn_msg[2], sp_p2fn, nrm_hdr_r, sg_vars) - Z.Ex.const(2), tag="gen.fn_kind2")

    sp_g.zero(_view_p2_hdr(c_lm_iacc, sp_p2lm, lm_ml, sg_vars) - exp_lm_idx, tag="gen.lm_iacc")
    sp_g.zero(_view_p2_hdr(c_lm_msg[0], sp_p2lm, n_vw, sg_vars) - exp_lm_idx, tag="gen.lm_h0")
    sp_g.zero(_view_p2_hdr(c_lm_msg[1], sp_p2lm, n_vw, sg_vars) - c_gtok.ex, tag="gen.lm_tok")

    sp_gv = ctx.space("gen.vec", [("s", sg_bits), ("k", k_bits)], padded=False, content=m_gen * kt)
    hL_2d = np.stack([o["h_in"] for o in wit.gen_st_fin_open])
    fng_2d = np.repeat(fn_o["gamma_main"][None, :], m_gen, axis=0)
    lmw_2d = np.stack([o["row"] for o in wit.gen_lm_open])
    c_hL, _, c_hL_abs = LG.add_signed_i14_col(cir, sp_gv, "hL", hL_2d.reshape(-1), max_abs_bits=13)
    c_fng, _, _ = LG.add_signed_i14_col(cir, sp_gv, "fng", fng_2d.reshape(-1))
    c_xfin, _, c_xfin_abs = LG.add_signed_i14_col(cir, sp_gv, "xfin", wit.gen_x_final.reshape(-1))
    c_lmw, _, c_lmw_abs = LG.add_signed_i14_col(cir, sp_gv, "lmw", lmw_2d.reshape(-1))

    ehL_b_arr = np.array([o["ehin_b"] for o in wit.gen_st_fin_open], dtype=np.int64)
    ehL_ex = _view_p2_hdr(c_gst_msg[3], sp_p2gst, st_hdr_r, sg_vars)
    gv_k_ex = Z.Ex.atom(Z.IndexP(sp_gv.vars("k"), 1))
    k_grid_gv = np.broadcast_to(np.arange(kt, dtype=np.int64)[None, :], (m_gen, kt))
    dm_g = np.full(m_gen, g.d_model, dtype=np.int64)
    LG.add_prefix_zero_pad_check(
        cir, sp_gv, tag="gen.dm_pad",
        coord_ex=gv_k_ex, coord_vals_1d=k_grid_gv.reshape(-1),
        bound_ex_on_vec=Z.Ex.atom(Z.View(c_g_dm.vec, varmap=sp_gv.vars("s"))),
        bound_vals_1d=np.repeat(dm_g, kt),
        max_bits=max(13, k_bits + 1),
        zero_cols=[("hL", c_hL), ("xfin", c_xfin)],
    )
    LG.add_canonical_dyadic_scale_check(
        cir, tag="gen.ehL_can", n_items=m_gen, sp_slot=sp_g, sp_vec=sp_gv,
        slot_vmap_on_vec=sp_gv.vars("s"), ind0_on_vec=sp_gv.ind(k=0),
        abs_ex_on_vec=c_hL_abs.ex, abs_2d=np.abs(hL_2d.astype(np.int64)),
        e_b_1d=ehL_b_arr, e_b_ex=ehL_ex, e_min_b=40, e_max_b=88, min_canonical_mag=4096,
        v_alpha_item=v_ag, coord_bounds=[("k", gv_k_ex, k_grid_gv, c_g_dm.ex, dm_g, max(12, k_bits))],
    )

    LG.add_positive_rmsnorm_check(
        cir, tag="gen.rms_fin", n_items=m_gen, sp_slot=sp_g, sp_vec=sp_gv,
        c_hraw=c_hL, hraw_2d=hL_2d, c_gamma=c_fng, gamma_2d=fng_2d,
        c_xout=c_xfin, xout_2d=wit.gen_x_final, v_alpha_item=v_ag,
    )
    fill_gen_hL = LG.bind_packed_i15_to_sponge(
        cir, tag="gen.rlc_hL", n_items=m_gen, sp_vec=sp_gv, c_val=c_hL,
        sp_p2=sp_p2gst, c_p2_msg=c_gst_msg, r_blk_offset=0, n_blk=n_vw,
        v_alpha_item=v_ag, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=gst_msgs[:, 0:n_vw, :],
    )
    fill_gen_fn = LG.bind_packed_i15_to_sponge(
        cir, tag="gen.rlc_fn", n_items=m_gen, sp_vec=sp_gv, c_val=c_fng,
        sp_p2=sp_p2fn, c_p2_msg=c_fn_msg, r_blk_offset=0, n_blk=n_vw,
        v_alpha_item=v_ag, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=fn_msgs[:, 0:n_vw, :],
    )
    fill_gen_lm = LG.bind_packed_i15_to_sponge(
        cir, tag="gen.rlc_lm", n_items=m_gen, sp_vec=sp_gv, c_val=c_lmw,
        sp_p2=sp_p2lm, c_p2_msg=c_lm_msg, r_blk_offset=0, n_blk=n_vw,
        v_alpha_item=v_ag, v_pw_blk=v_pw_blk, v_pw_lane=v_pw_lane, ch_lane=ch_lane,
        p2_msgs_slice_3d=lm_msgs[:, 0:n_vw, :],
    )

    # `lm_head[gen_tok] @ x_final` dot + certified box on `sp_g`
    lm_craw = np.sum(lmw_2d * wit.gen_x_final, axis=1).astype(np.int64)
    lm_araw = np.sum(np.abs(lmw_2d) * np.abs(wit.gen_x_final), axis=1).astype(np.int64)
    lm_cq = (lm_craw // 1024).astype(np.int64)
    lm_crem = (lm_craw - 1024 * lm_cq).astype(np.int64)
    lm_aq = (lm_araw // 1024).astype(np.int64)
    lm_arem = (lm_araw - 1024 * lm_aq).astype(np.int64)
    lm_rad_shift = 7 if kt >= 1024 else 5
    lm_rad_div = 1 << lm_rad_shift
    lm_rad_add = 64 if kt >= 1024 else 512
    lm_rq = lm_aq >> lm_rad_shift
    lm_rrem = lm_aq & (lm_rad_div - 1)
    lm_rad = lm_rq + lm_rad_add
    glog_1d = np.array([o["logit_q8"] for o in wit.gen_open], dtype=np.int64)
    lm_sp = lm_rad + glog_1d - lm_cq
    lm_sm = lm_rad - glog_1d + lm_cq
    if not Z.FORCE and (int(lm_sp.min()) < 0 or int(lm_sm.min()) < 0):
        raise Z.ProofError(f"gen.lm_head box violated: min sp={int(lm_sp.min())}, sm={int(lm_sm.min())}")
    LM_BIAS = 1 << 40
    c_lcraw = sp_g.col("lm_craw", lm_craw, phase=1)
    c_laraw = sp_g.col("lm_araw", lm_araw, phase=1)
    c_lcq = sp_g.col("lm_cq", lm_cq, phase=1)
    c_lcqb = sp_g.col("lm_cqb", lm_cq + LM_BIAS, phase=1)
    c_lcrem = sp_g.col("lm_crem", lm_crem, phase=1)
    c_laq = sp_g.col("lm_aq", lm_aq, phase=1)
    c_larem = sp_g.col("lm_arem", lm_arem, phase=1)
    c_lrq = sp_g.col("lm_rq", lm_rq, phase=1)
    c_lrrem = sp_g.col("lm_rrem", lm_rrem, phase=1)
    c_lsp = sp_g.col("lm_sp", lm_sp, phase=1)
    c_lsm = sp_g.col("lm_sm", lm_sm, phase=1)

    gv_s = sp_gv.vars("s")
    ag_gv = Z.Ex.atom(Z.View(v_ag, varmap=gv_s))
    cir.sumzero(sp_gv.nv, sp_gv.sel() * ag_gv * (c_lmw.ex * c_xfin.ex - sp_gv.ind(k=0) * Z.Ex.atom(Z.View(c_lcraw.vec, varmap=gv_s))), eq_vars=(), tag="gen.lm_dot")
    cir.sumzero(sp_gv.nv, sp_gv.sel() * ag_gv * (c_lmw_abs.ex * c_xfin_abs.ex - sp_gv.ind(k=0) * Z.Ex.atom(Z.View(c_laraw.vec, varmap=gv_s))), eq_vars=(), tag="gen.lm_adot")
    sp_g.zero(c_lcraw.ex - (Z.Ex.const(1024) * c_lcq.ex + c_lcrem.ex), tag="gen.lm_cdiv")
    sp_g.zero(c_laraw.ex - (Z.Ex.const(1024) * c_laq.ex + c_larem.ex), tag="gen.lm_adiv")
    sp_g.zero(c_lcqb.ex - (c_lcq.ex + Z.Ex.const(LM_BIAS % P)), tag="gen.lm_cbias")
    sp_g.zero(c_laq.ex - (Z.Ex.const(lm_rad_div) * c_lrq.ex + c_lrrem.ex), tag="gen.lm_rdiv")
    sp_g.zero(c_lsp.ex - (c_lrq.ex + Z.Ex.const(lm_rad_add) + c_glog.ex - c_lcq.ex), tag="gen.lm_box_p")
    sp_g.zero(c_lsm.ex - (c_lrq.ex + Z.Ex.const(lm_rad_add) - c_glog.ex + c_lcq.ex), tag="gen.lm_box_m")
    LG.range_check_exact_bits(cir, sp_g, "gen.lcrem", c_lcrem, lm_crem, 10)
    LG.range_check_exact_bits(cir, sp_g, "gen.larem", c_larem, lm_arem, 10)
    LG.range_check_exact_bits(cir, sp_g, "gen.lcqb", c_lcqb, lm_cq + LM_BIAS, 42)
    LG.range_check_exact_bits(cir, sp_g, "gen.laq", c_laq, lm_aq, 42)
    LG.range_check_exact_bits(cir, sp_g, "gen.lrrem", c_lrrem, lm_rrem, lm_rad_shift)
    LG.range_check(cir, sp_g, "gen.lrq", c_lrq, lm_rq, LG.N_LIMBS_U42)
    LG.range_check(cir, sp_g, "gen.lsp", c_lsp, lm_sp, LG.N_LIMBS_U42)
    LG.range_check(cir, sp_g, "gen.lsm", c_lsm, lm_sm, LG.N_LIMBS_U42)

    # =========================================================================
    # 6. `sp_vis_dfa`: 100% Deterministic JSON Schema DFA Enforcement Across ALL `vis_tokens` (Zero Stop-ID Leak!)
    # =========================================================================
    dfa_tok_bits = env.dfa_tree_depth - env.dfa_state_bits
    m_vd = env.max_dfa_vis
    svd_bits = LG.safe_bits(m_vd, min_bits=6)
    sp_vd = ctx.space("vdfa.slot", [("s", svd_bits)], padded=False, content=m_vd)
    svd_vars = sp_vd.vars("s")
    v_idx_ex = Z.Ex.atom(Z.IndexP(svd_vars, 1))
    dfa_seq_all = list(wit.vis_tokens)
    dfa_on = int(stmt.dfa_active)

    c_vd_ndfa = sp_vd.col("ndfa", np.full(m_vd, n_dfa_steps, dtype=np.int64), phase=1)
    LG.bind_scalar_from_space(cir, dst_sp=sp_vd, dst_col=c_vd_ndfa, src_vec=c_cdfa.vec, src_offset=n_tok_cap - 1, tag="vdfa.ndfa")

    # Enforce `1 <= n_dfa_steps <= max_dfa_vis` whenever `dfa_active == 1`!
    vd_cap_sl = np.full(m_vd, max(0, m_vd - n_dfa_steps) if dfa_on == 1 else 0, dtype=np.int64)
    vd_nm1_sl = np.full(m_vd, max(0, n_dfa_steps - 1) if dfa_on == 1 else 0, dtype=np.int64)
    c_vd_cap = sp_vd.col("cap_sl", vd_cap_sl, phase=1)
    c_vd_nm1 = sp_vd.col("nm1_sl", vd_nm1_sl, phase=1)
    sp_vd.zero(Z.Ex.atom(pub_dfa_act) * (c_vd_cap.ex - (Z.Ex.const(m_vd) - c_vd_ndfa.ex)), tag="vdfa.cap_eq")
    sp_vd.zero((Z.Ex.const(1) - Z.Ex.atom(pub_dfa_act)) * c_vd_cap.ex, tag="vdfa.cap_zoff")
    sp_vd.zero(Z.Ex.atom(pub_dfa_act) * (c_vd_nm1.ex - (c_vd_ndfa.ex - Z.Ex.const(1))), tag="vdfa.ge1_eq")
    sp_vd.zero((Z.Ex.const(1) - Z.Ex.atom(pub_dfa_act)) * c_vd_nm1.ex, tag="vdfa.ge1_zoff")
    LG.range_check(cir, sp_vd, "vdfa.cap", c_vd_cap, vd_cap_sl, LG.N_LIMBS_U21)
    LG.range_check(cir, sp_vd, "vdfa.ge1", c_vd_nm1, vd_nm1_sl, LG.N_LIMBS_U21)

    v_grid = np.arange(m_vd, dtype=np.int64)
    vd_lt_nvis = (v_grid < n_dfa_steps).astype(np.uint8)
    vd_lt_sl = np.where(vd_lt_nvis == 1, n_dfa_steps - 1 - v_grid, v_grid - n_dfa_steps).astype(np.int64)
    vd_act = (vd_lt_nvis * dfa_on).astype(np.uint8)
    vd_last = ((vd_act == 1) & (v_grid == n_dfa_steps - 1)).astype(np.uint8)
    vd_ltsl_inv = np.array([
        pow(int(vd_lt_sl[v]) % P, P - 2, P) if (vd_act[v] == 1 and vd_last[v] == 0 and int(vd_lt_sl[v]) % P != 0) else 0
        for v in range(m_vd)
    ], dtype=np.uint64)
    vd_tok = np.array([int(dfa_seq_all[v]) if vd_act[v] else 0 for v in range(m_vd)], dtype=np.int64)
    vd_st = np.array([int(wit.vis_dfa_states[v]) if vd_act[v] else 0 for v in range(m_vd)], dtype=np.int64)
    vd_nxt = np.array([int(wit.vis_dfa_states[v + 1]) if vd_act[v] else 0 for v in range(m_vd)], dtype=np.int64)

    c_vlt = sp_vd.col("lt_nv", vd_lt_nvis, phase=1)
    c_vltsl = sp_vd.col("lt_sl", vd_lt_sl, phase=1)
    c_vact = sp_vd.col("act", vd_act, phase=1)
    c_vlast = sp_vd.col("is_last", vd_last, phase=1)
    c_vlinv = sp_vd.col("ltsl_inv", vd_ltsl_inv, phase=1)
    c_vtok = sp_vd.col("tok", vd_tok, phase=1)
    c_vst = sp_vd.col("st", vd_st, phase=1)
    c_vnxt = sp_vd.col("nxt", vd_nxt, phase=1)
    c_valw = sp_vd.col("alw", wit.vis_dfa_allowed, phase=1)
    c_vacc = sp_vd.col("acc", wit.vis_dfa_accept, phase=1)

    sp_vd.zero(c_vlt.ex * (c_vlt.ex - Z.Ex.const(1)), tag="vdfa.lt_bool")
    sp_vd.zero(
        c_vltsl.ex - (
            c_vlt.ex * (c_vd_ndfa.ex - Z.Ex.const(1) - v_idx_ex)
            + (Z.Ex.const(1) - c_vlt.ex) * (v_idx_ex - c_vd_ndfa.ex)
        ),
        tag="vdfa.lt_bidir",
    )
    LG.range_check(cir, sp_vd, "vdfa.ltsl", c_vltsl, vd_lt_sl, LG.N_LIMBS_U21)
    sp_vd.zero(c_vact.ex - Z.Ex.atom(pub_dfa_act) * c_vlt.ex, tag="vdfa.act_eq")
    sp_vd.zero(c_vlast.ex * (c_vlast.ex - Z.Ex.const(1)), tag="vdfa.last_bool")
    sp_vd.zero((Z.Ex.const(1) - c_vact.ex) * c_vlast.ex, tag="vdfa.last_zoff")
    sp_vd.zero(c_vlast.ex * c_vltsl.ex, tag="vdfa.last_sl0")
    sp_vd.zero((c_vact.ex - c_vlast.ex) * (c_vltsl.ex * c_vlinv.ex - Z.Ex.const(1)), tag="vdfa.last_ne")
    sp_vd.zero((Z.Ex.const(1) - c_vact.ex + c_vlast.ex) * c_vlinv.ex, tag="vdfa.linv_zoff")

    sp_vd.zero((Z.Ex.const(1) - c_vact.ex) * c_vtok.ex, tag="vdfa.tok_zoff")
    sp_vd.zero((Z.Ex.const(1) - c_vact.ex) * c_vst.ex, tag="vdfa.st_zoff")
    sp_vd.zero((Z.Ex.const(1) - c_vact.ex) * c_vnxt.ex, tag="vdfa.nxt_zoff")
    sp_vd.zero(c_valw.ex * (c_valw.ex - Z.Ex.const(1)), tag="vdfa.alw_bool")
    sp_vd.zero(c_vacc.ex * (c_vacc.ex - Z.Ex.const(1)), tag="vdfa.acc_bool")
    sp_vd.zero(c_vact.ex * (c_valw.ex - Z.Ex.const(1)), tag="vdfa.alw_one")
    sp_vd.zero((Z.Ex.const(1) - c_vact.ex) * c_valw.ex, tag="vdfa.alw_zoff")
    sp_vd.zero((Z.Ex.const(1) - c_vact.ex) * c_vacc.ex, tag="vdfa.acc_zoff")
    # Final visible token MUST transition into an accepting DFA state!
    sp_vd.zero(c_vlast.ex * (Z.Ex.const(1) - c_vacc.ex), tag="vdfa.final_accept")

    vd_lk_v = np.where(vd_act == 1, v_grid, n_dfa_steps).astype(np.int64)
    c_vlkv = sp_vd.col("lk_v", vd_lk_v, phase=1)
    sp_vd.zero(c_vlkv.ex - (c_vact.ex * v_idx_ex + (Z.Ex.const(1) - c_vact.ex) * c_vd_ndfa.ex), tag="vdfa.lkv_eq")
    cir.lookup(
        "tok_vis", sp_vd.nv,
        [c_vlkv.ex, c_vtok.ex, c_vact.ex, c_vst.ex, c_vnxt.ex, Z.Ex.const(1)],
        sel=sp_vd.sel(),
        vals=[vd_lk_v, vd_tok, vd_act.astype(np.int64), vd_st, vd_nxt, np.ones(m_vd, dtype=np.int64)],
        sel_vals=np.ones(m_vd, dtype=np.int64),
    )

    vd_lval = (4 * vd_nxt + 2 * wit.vis_dfa_accept.astype(np.int64) + wit.vis_dfa_allowed.astype(np.int64)).astype(np.uint64)
    sp_p2vd, c_p2vd_lv, c_p2vd_iacc, vd_ml = P2M.add_indexed_merkle_openings_region(
        ctx, "vdfa.p2d", n_items=m_vd, tree_depth=env.dfa_tree_depth,
        root_pub_atoms=pub_dfa_root, active_pub_atom=pub_dfa_act,
        leaf_vals_1d=vd_lval, siblings_3d=wit.vis_dfa_sibs, dir_bits_2d=wit.vis_dfa_dirs,
        item_active_1d=vd_act, min_s_bits=svd_bits, B=p2_B,
    )
    p2vd_s = svd_vars[:sp_p2vd.axes[0][1]]
    sp_vd.zero((Z.Ex.const(4) * c_vnxt.ex + Z.Ex.const(2) * c_vacc.ex + c_valw.ex) - _view_p2_hdr(c_p2vd_lv, sp_p2vd, 0, p2vd_s), tag="vdfa.lv")
    sp_vd.zero((Z.Ex.const(1 << dfa_tok_bits) * c_vst.ex + c_vtok.ex) - _view_p2_hdr(c_p2vd_iacc, sp_p2vd, vd_ml, p2vd_s), tag="vdfa.idx")
    sp_vd.zero(c_vact.ex - _view_p2_hdr(sp_p2vd._c_item_act, sp_p2vd, vd_ml, p2vd_s), tag="vdfa.iact")

    # =========================================================================
    # Phase-10 Interactive Witness Filler
    # =========================================================================
    def _fill_p10(_cir, phase_chs):
        r_tok, r_gemm, r_lane, r_blk = phase_chs[0]
        acc_r = np.zeros((3, n_tok_cap), dtype=np.uint64)
        acc_v = np.zeros((3, n_tok_cap), dtype=np.uint64)
        cur_r, cur_v = ZERO, ZERO
        for t in range(n_tok_cap - 1):
            if is_req[t]:
                cur_r = hadd(hmul(cur_r, r_tok), hf(int(tok_arr[t]) % P))
            if is_vis[t]:
                cur_v = hadd(hmul(cur_v, r_tok), hf(int(tok_arr[t]) % P))
            acc_r[:, t + 1] = cur_r
            acc_v[:, t + 1] = cur_v
        v_acc_req.vals = acc_r
        v_acc_vis.vals = acc_v

        tpow = LG.eval_pow_arr(r_tok, n_tok_cap)
        v_tpow.vals = tpow
        rlc_sys = ZERO
        for t, tk in enumerate(wit.sys_tokens):
            rlc_sys = hadd(rlc_sys, hmul((int(tpow[0, t]), int(tpow[1, t]), int(tpow[2, t])), hf((int(tk) + 1) % P)))
        s_arr = np.zeros((3, 1), dtype=np.uint64)
        s_arr[:, 0] = rlc_sys
        v_sys_rlc.vals = s_arr
        r8 = ONE
        for _ in range(8):
            r8 = hmul(r8, r_tok)
        bpow = np.zeros((3, sp_cfg.content), dtype=np.uint64)
        cb = ONE
        for b in range(menv.sys_blocks):
            bpow[:, b] = cb
            cb = hmul(cb, r8)
        v_cfg_bpow.vals = bpow

        nsys_i = int(cnt_sys[-1])
        p_nsys = (int(tpow[0, nsys_i]), int(tpow[1, nsys_i]), int(tpow[2, nsys_i]))
        pns_arr = np.zeros((3, st_stride + 1), dtype=np.uint64)
        pns_arr[:, 0] = p_nsys
        pns_arr[:, st_stride] = p_nsys
        v_pow_nsys.vals = pns_arr

        rlc_hist = ZERO
        rlc_nh = ZERO
        for t in range(n_tok_cap):
            if is_hist[t]:
                rlc_hist = hadd(rlc_hist, hmul((int(tpow[0, t]), int(tpow[1, t]), int(tpow[2, t])), hf((int(tok_arr[t]) + 1) % P)))
            if is_nh[t]:
                rlc_nh = hadd(rlc_nh, hmul((int(tpow[0, t]), int(tpow[1, t]), int(tpow[2, t])), hf((int(tok_arr[t]) + 1) % P)))
        h0_arr = np.zeros((3, 1), dtype=np.uint64)
        h0_arr[:, 0] = rlc_hist
        v_hist0_rlc.vals = h0_arr

        nh_arr = np.zeros((3, st_stride + 1), dtype=np.uint64)
        nh_arr[:, 0] = rlc_nh
        nh_arr[:, st_stride] = rlc_nh
        v_nh_rlc.vals = nh_arr

        st_bpow = np.zeros((3, sp_p2st.content), dtype=np.uint64)
        for s_item in range(2):
            cb_s = p_nsys
            for b in range(hb):
                st_bpow[:, s_item * st_stride + b] = cb_s
                cb_s = hmul(cb_s, r8)
        v_st_bpow.vals = st_bpow

        pw_blk_arr = LG.eval_pow_arr(r_blk, max_blk_len)
        pw_lane_arr = LG.eval_pow_arr(r_lane, 8)
        v_pw_blk.vals = pw_blk_arr
        v_pw_lane.vals = pw_lane_arr

        v_ae.vals = LG.eval_pow_arr(r_gemm, m_emb)
        v_ag.vals = LG.eval_pow_arr(r_gemm, m_gen)
        fill_emb_st(pw_blk_arr, pw_lane_arr)
        fill_emb_row(pw_blk_arr, pw_lane_arr)
        fill_attn_p10(r_gemm, pw_blk_arr, pw_lane_arr)
        fill_mlp_p10(r_gemm, pw_blk_arr, pw_lane_arr)
        fill_gen_hL(pw_blk_arr, pw_lane_arr)
        fill_gen_fn(pw_blk_arr, pw_lane_arr)
        fill_gen_lm(pw_blk_arr, pw_lane_arr)

    return (
        cir,
        _fill_p10,
        {(0, 0): ch_tok, (0, 1): ch_gemm, (0, 2): ch_lane, (0, 3): ch_blk},
        pub_vals,
        pub_seqs,
        [ph_req, ph_vis],
    )


class _ZeroTree:
    """Fixed-depth stand-in Merkle tree (all-zero siblings) for descriptor-only compilation: the static
    `CircuitDesc` depends ONLY on the public envelope (region shapes, Merkle depths, constraint set), never on any
    sibling or leaf value."""

    def __init__(self, depth: int):
        self.depth = int(depth)
        self.n_leaves = 1 << self.depth

    @property
    def root(self) -> np.ndarray:
        return np.zeros(4, dtype=np.uint64)

    def open(self, leaf_idx: int) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((self.depth, 4), dtype=np.uint64), np.zeros(self.depth, dtype=np.uint8)


_DESC_CACHE: dict = {}


def compile_llm_v3_descriptor_and_root(
    env: FTC.FullInferenceEnvelope,
    *,
    queries: int = 128,
    gkr_masks: int = 8,
    profile: dict = R2.LLM_STD_V1,
) -> tuple[bytes, bytes]:
    """Deterministically compile `(desc_bytes, circuit_root)` of the ONE unified circuit from the public
    `FullInferenceEnvelope` ALONE (zero server input, zero checkpoint access) for zero-trust clients.

    The circuit is compiled descriptor-only (`Z.FORCE`, no proof) over a fixed, public, deterministic dummy instance:
    a 1-layer synthetic dense model (`synthetic_ckpt`, seed 0) committed and traced under reduced Merkle depths, whose
    weight / trace trees are then replaced by all-zero trees of the envelope's true depths.  Because the descriptor is a
    function of the envelope alone (pinned by every honest proof: `art.circuit_root == compile_llm_v3_descriptor_and_root
    (env)[1]` across all families), the dummy values never influence `(desc, circuit_root)`."""
    import dataclasses
    import tempfile
    from ..runtime import synthetic_ckpt as SC

    key = (env, queries, gkr_masks, repr(sorted(profile.items())))
    hit = _DESC_CACHE.get(key)
    if hit is not None:
        return hit
    menv = env.menv
    menv_s = dataclasses.replace(menv, weight_tree_depth=min(menv.weight_tree_depth, 16))
    env_s = dataclasses.replace(env, menv=menv_s, trace_tree_depth=min(env.trace_tree_depth, 14))
    geo = SC.SynthGeom(d_model=menv.t_o * 4, vocab=16, n_layers=1, n_q=2, n_kv=1,
                       head_dim=min(16, menv.head_dim_max), d_ff=menv.t_o * 4, eos_id=3)
    with tempfile.TemporaryDirectory(prefix="fpn_desc_") as td:
        ck = SC.write_ckpt("dense", Path(td) / "d", seed=0, geom=geo)
        mc = FMC.MoEModelCommitment.build_from_safetensors(
            ck, menv_s, max_layers=env.max_layers, max_rope_pos=env.t_pad, sys_tokens=[5])
    req, gen = [6, 7], [8]
    fwd = FW.unified_reference_forward(mc, [5] + req)
    trace = FW.build_unified_trace(env_s, mc, fwd, n_prompt=3, gen_tokens=gen)
    mc.menv = menv
    mc.tree = _ZeroTree(menv.weight_tree_depth)
    trace.env = env
    trace.tree = _ZeroTree(env.trace_tree_depth)
    z4 = (0, 0, 0, 0)
    stmt_d = FTC.FullInferenceStatement(
        challenge_mode=1, model_id=z4, trace_root=z4, dfa_root=z4,
        st_prev=bytes(32), st_new=bytes(32), nonce_c=bytes(16), nonce_s=bytes(16),
        req_tokens=req, vis_tokens=gen, finish_reason=1, max_tokens=1,
        temperature_scaled=0, top_p_scaled=1048576, dfa_active=0, dfa_init_state=0, c_ext=bytes(32),
    )
    old_f = Z.FORCE
    Z.FORCE = True
    try:
        wit_d = FW.extract_welded_witness(env, stmt_d, mc, trace, None, cot_tokens=[], stop_tokens=[],
                                          next_st_words=np.zeros(env.n_st_anchor_blocks * 8, dtype=np.uint64))
        art = compile_and_prove_llm_v3(
            env, stmt_d, wit_d, queries=queries, gkr_masks=gkr_masks, profile=profile, _desc_only=True,
        )
    finally:
        Z.FORCE = old_f
    _DESC_CACHE[key] = (art.desc, art.circuit_root)
    return art.desc, art.circuit_root


def verify_llm_v3_dual(
    art: R2.Relation2Artifacts,
    stmt: FTC.FullInferenceStatement,
    *,
    expected_desc: bytes | None = None,
    expected_circuit_root: bytes | None = None,
    expected_c_pre: bytes | None = None,
    expected_c_ext: bytes | None = None,
    rust_bin: Path | None = None,
) -> tuple[bool, str, float, float]:
    """Verify an `8 MiB FPN2` Relation 2 v2 proof via BOTH zero-dependency Rust `fpn-verify`
    AND detached pure-Python `fpn_verify_ref` (enforcing external-seed `C_pre` pinning)."""
    c_desc = expected_desc if expected_desc is not None else art.desc
    c_root = expected_circuit_root or art.circuit_root
    if stmt.challenge_mode == 1:
        exp_cpre = stmt.c_pre() if expected_c_pre is None else expected_c_pre
        exp_cext = stmt.c_ext if expected_c_ext is None else expected_c_ext
        if stmt.c_pre() != bytes(exp_cpre) or stmt.c_ext != bytes(exp_cext):
            return False, "REJECTED: E_CPRE_MISMATCH", 0.0, 0.0

    repo_root = Path(__file__).resolve().parents[3]
    s_dig = stmt.digest()
    raw_pub = stmt.public_inputs_bytes()
    rbin = rust_bin or (repo_root / "core" / "target" / "release" / "fpn-verify")

    # Isolated CPU-only environment (`CUDA_VISIBLE_DEVICES=""`) with ZERO prover PYTHONPATH!
    # The environment is NEVER read from Python here (only `runtime/budget.py` may): the POSIX `env` utility unsets
    # the prover `PYTHONPATH` and blanks `CUDA_VISIBLE_DEVICES` for both detached verifier subprocesses.
    iso_pre = ["env", "-u", "PYTHONPATH", "CUDA_VISIBLE_DEVICES="]
    py_pre = iso_pre + [f"PYTHONPATH={repo_root / 'verifier' / 'python'}"]

    with tempfile.TemporaryDirectory() as td:
        p_c = Path(td) / "proof.fpn2"
        p_d = Path(td) / "desc.bin"
        p_p = Path(td) / "pub.bin"
        p_c.write_bytes(art.container)
        p_d.write_bytes(c_desc)
        p_p.write_bytes(raw_pub)

        t0 = time.perf_counter()
        res_py = subprocess.run(
            py_pre + [sys.executable, "-m", "fpn_verify_ref", str(p_c),
             "--circuit-desc", str(p_d), "--public-inputs", str(p_p),
             "--circuit-root", c_root.hex(), "--stmt-digest", s_dig.hex()],
            capture_output=True, text=True, timeout=60,
        )
        t_py_ms = (time.perf_counter() - t0) * 1000.0
        v_py = (res_py.stdout.strip() or res_py.stderr.strip()).splitlines()[-1]

        t1 = time.perf_counter()
        res = subprocess.run(
            iso_pre + [str(rbin), str(p_c), "--circuit-desc", str(p_d), "--public-inputs", str(p_p),
                       "--circuit-root", c_root.hex(), "--stmt-digest", s_dig.hex()],
            capture_output=True, text=True, timeout=60,
        )
        t_rs_ms = (time.perf_counter() - t1) * 1000.0
        v_rs = (res.stdout.strip() or res.stderr.strip()).splitlines()[-1]

    if v_rs != v_py:
        raise AssertionError(f"Rust ({v_rs}) != Detached Python ({v_py})")
    return v_rs == "VERIFIED", v_rs, t_rs_ms, t_py_ms
