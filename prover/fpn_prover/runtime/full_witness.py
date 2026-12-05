# SPDX-License-Identifier: Apache-2.0
"""Welded Full-Checkpoint Witness Extractor, Synthetic Reference Model, & Live HF Trace Recorder.

Implements:
  1. `FullInferenceWitness`: complete private witness for `prover/fpn_prover/circuit/llm_v3.py`
     with ZERO partial-checkpoint shortcuts and ZERO disconnected activations;
  2. `extract_welded_witness`: deterministically derives ALL stratified prefill + decode draws
     from `Public(spot_seed)` and opens every required Merkle leaf across `model_id`, `trace_root`,
     and `dfa_root`;
  3. `build_synthetic_full_case`: builds a genuine multi-layer (`s_k_down >= 2`, `gqa_ratio >= 2`,
     `head_dim <= head_dim_max`, `RoPE` + `QK-Norm` + full-prefix `FlashAttention` + `SwiGLU`)
     synthetic model & trace for fast CPU tests and soundness/mutation/wbforge audits;
  4. `record_hf_causal_lm_trace`: runs a real HuggingFace PyTorch model (`Qwen3-0.6B`, `Qwen3-4B`,
     `Llama-3.2-1B-Instruct`, ...) in native `bf16` `R32` (`allow_bf16_reduced_precision_reduction=False`),
     capturing 100% genuine GPU forward tensors + genuine full-prefix FlashAttention `o` & natural
     `softmax_lse` (0 replay, 0 4-key toy replacement!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..circuit import poseidon2_merkle as P2M
from . import full_model_commit as FMC
from . import full_trace_commit as FTC


def build_dfa_tree(
    env: FTC.FullInferenceEnvelope,
    allowed_mask_2d: np.ndarray | None = None,
    *,
    B=None,
) -> P2M.Poseidon2Tree:
    """Build fixed-depth stateful Poseidon2 DFA Merkle tree (`dfa_root`) with ZERO private stop-token inputs!
    Each leaf `(st, tok)` encodes `4 * next_state + 2 * accept_after + allowed`."""
    dfa_tok_bits = env.dfa_tree_depth - env.dfa_state_bits
    n_states = 1 << env.dfa_state_bits
    n_tok_slots = 1 << dfa_tok_bits
    n_full = 1 << env.dfa_tree_depth
    leaves = np.zeros((n_full, 4), dtype=np.uint64)
    for st in range(n_states):
        base = st * n_tok_slots
        if allowed_mask_2d is not None:
            allow_1d = np.zeros(n_tok_slots, dtype=np.int64)
            m = min(n_tok_slots, allowed_mask_2d.shape[1])
            allow_1d[:m] = (np.asarray(allowed_mask_2d[st, :m], dtype=np.int64) & 1)
        else:
            allow_1d = np.ones(n_tok_slots, dtype=np.int64)
            allow_1d[0] = 0
        nxt = np.where(allow_1d == 1, (st + 1) % n_states, 0)
        acc = allow_1d
        leaves[base:base + n_tok_slots, 0] = (4 * nxt + 2 * acc + allow_1d).astype(np.uint64)
    return P2M.Poseidon2Tree.build(leaves, depth=env.dfa_tree_depth, B=B)


def eval_dfa_trajectory(
    vis_tokens: list[int],
    *,
    dfa_init_state: int = 0,
    dfa_state_bits: int = 2,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    n_states = 1 << dfa_state_bits
    states = [int(dfa_init_state) % n_states]
    alw = np.zeros(len(vis_tokens), dtype=np.uint8)
    acc = np.zeros(len(vis_tokens), dtype=np.uint8)
    for idx, tk in enumerate(vis_tokens):
        t = int(tk)
        if t == 0:
            alw[idx] = 0
            acc[idx] = 0
            states.append(0)
        else:
            alw[idx] = 1
            acc[idx] = 1
            states.append((states[-1] + 1) % n_states)
    return states, alw, acc


def gemm_certified_radius(wi: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Tight R32 BF16 certified box radius in `cen_q = (wi @ xi) // 1024` units,
    strictly bounded by the in-circuit algebraic ceiling `(adot_q >> rad_shift) + rad_add`."""
    kt = int(wi.shape[-1])
    rad_shift = 7 if kt >= 1024 else 5
    rad_add = 64 if kt >= 1024 else 512
    cen_q = (wi.astype(np.int64) @ xi.astype(np.int64)) // 1024
    adot_q = (np.abs(wi.astype(np.int64)) @ np.abs(xi.astype(np.int64))) // 1024
    cap = (adot_q >> rad_shift) + rad_add
    slope = 0.0035 if kt >= 1024 else 0.012
    base_add = 24 if kt >= 1024 else 64
    r = (
        np.ceil(slope * adot_q + (2.0 ** -8) * np.abs(cen_q)).astype(np.int64)
        + ((np.abs(wi.astype(np.int64)).sum(axis=1) + int(np.abs(xi.astype(np.int64)).sum())) >> 11)
        + base_add
    )
    return np.minimum(np.maximum(r, 24), cap)


@dataclass
class FullInferenceWitness:
    """Complete private witness for the welded `LLM_INFERENCE_V2` (`llm_v3.py`) circuit."""
    geom: FMC.PrivateModelGeometry
    sys_tokens: list[int]
    hist_tokens: list[int]           # private prior-turn history opened from `St_prev` (0 leak on Turn > 0!)
    req_tokens: list[int]            # current-turn public request delta ONLY
    cot_tokens: list[int]            # private `<think>...</think>` reasoning
    vis_tokens: list[int]            # pure visible content tokens ONLY (0 `eos_id` / `tool_end_id`!)
    stop_tokens: list[int]           # private 0- or 1-token terminal stop (`[eos_id]`, `[tool_end_id]`, or `[]`)
    prev_st_words: np.ndarray        # (n_st_anchor_blocks * 8,) uint64 preimage of `St_prev` (zeros on Turn 0)
    next_st_words: np.ndarray        # (n_st_anchor_blocks * 8,) uint64 preimage of `St_new`
    cfg_salt_fp4: np.ndarray
    cfg_siblings: np.ndarray
    cfg_dir_bits: np.ndarray
    vis_dfa_states: list[int]        # len(vis_tokens) + len(stop_tokens) + 1 states

    # 1. `sp_emb` (`m_emb` draws: prefill + decode)
    emb_draw_slo: np.ndarray         # (m_emb,) int64
    emb_draw_modn: np.ndarray        # (m_emb,) int64
    emb_t: np.ndarray                # (m_emb,) int64
    emb_tok: np.ndarray              # (m_emb,) int64
    emb_st_open: list[dict]          # len m_emb: State(t, 0) openings
    emb_row_open: list[dict]         # len m_emb: embed_tokens[tok[t]] openings

    # 2. `sp_attn_sub` (`m_attn` draws: prefill + decode)
    attn_draw_slo: np.ndarray        # (8 * m_attn,) int64
    attn_draw_modn: np.ndarray       # (8 * m_attn,) int64
    attn_t: np.ndarray               # (m_attn,) int64
    attn_l: np.ndarray               # (m_attn,) int64
    attn_q_hd: np.ndarray            # (m_attn,) int64
    attn_kv_hd: np.ndarray           # (m_attn,) int64
    attn_tau_p: np.ndarray           # (m_attn,) int64
    attn_u_q: np.ndarray             # (m_attn,) int64
    attn_r_o: np.ndarray             # (m_attn,) int64
    attn_st_q_open: list[dict]       # len m_attn: State(t_a, l_a)
    attn_st_p_open: list[dict]       # len m_attn: State(tau_p, l_a) (KV producer!)
    attn_norm_open: list[dict]       # len m_attn: norm_leaf[2 * l_a]
    attn_rope_q_open: list[dict]     # len m_attn: rope_leaf[t_a]
    attn_rope_p_open: list[dict]     # len m_attn: rope_leaf[tau_p]
    attn_wq_open: list[dict]         # len m_attn: q_proj tile
    attn_wk_open: list[dict]         # len m_attn: k_proj tile
    attn_wv_open: list[dict]         # len m_attn: v_proj tile
    attn_wo_open: list[dict]         # len m_attn: o_proj tile
    attn_qlse_open: list[dict]       # len m_attn: pre-committed Q_LSE(t_a, l_a, q_hd)
    attn_kraw_open: list[dict]       # len m_attn: pre-committed K_RAW(tau_p, l_a, kv_hd)
    attn_kv_pages_open: list[list[dict]]  # (m_attn, n_kv_pages_max): ALL causal KV pages!
    attn_x_q: np.ndarray             # (m_attn, k_tile) int64
    attn_x_p: np.ndarray             # (m_attn, k_tile) int64
    attn_q_raw_hd: np.ndarray        # (m_attn, head_dim_max) int64
    attn_k_raw_hd: np.ndarray        # (m_attn, head_dim_max) int64
    attn_eqr_b: np.ndarray           # (m_attn,) int64 biased e_qraw + 64
    attn_ekr_b: np.ndarray           # (m_attn,) int64 biased e_kraw + 64
    attn_q_norm_hd: np.ndarray       # (m_attn, head_dim_max) int64
    attn_k_norm_hd: np.ndarray       # (m_attn, head_dim_max) int64
    attn_q_post_hd: np.ndarray       # (m_attn, head_dim_max) int64
    attn_k_post_hd: np.ndarray       # (m_attn, head_dim_max) int64
    attn_v_prod_sl: np.ndarray       # (m_attn, t_o) int64 (in `cen_q` units of `W_v @ x_p`)
    attn_yo_obs: np.ndarray          # (m_attn, t_o) int64 (in `cen_q` units of `W_o @ o_attn`)

    # 4. `sp_gen_out` (`m_gen` draws across `[0, n_gen)`)
    gen_draw_slo: np.ndarray         # (m_gen,) int64
    gen_draw_modn: np.ndarray        # (m_gen,) int64
    gen_g_idx: np.ndarray            # (m_gen,) int64
    gen_open: list[dict]             # len m_gen: Gen(g) from Quadrant (1, 1)
    gen_st_fin_open: list[dict]      # len m_gen: State(gen_start + g - 1, L) from Quadrant (0, 0)!
    gen_fnorm_open: dict             # norm_leaf[2 * L] (final_norm)
    gen_lm_open: list[dict]          # len m_gen: lm_head[gen_tok[g]] from `model_id`
    gen_x_final: np.ndarray          # (m_gen, k_tile) int64
    # --- 5. `sp_vis_dfa`: 100% deterministic JSON Schema DFA openings across `vis_tokens` ---
    vis_dfa_allowed: np.ndarray      # (max_dfa_vis,) uint8
    vis_dfa_accept: np.ndarray       # (max_dfa_vis,) uint8
    vis_dfa_sibs: np.ndarray         # (max_dfa_vis, dfa_tree_depth, 4) uint64
    vis_dfa_dirs: np.ndarray         # (max_dfa_vis, dfa_tree_depth) uint8
    # --- 6. unified Dense / Sparse-MoE FFN + attention extension: {"mc": MoEModelCommitment, "trace": trace, "attn"} ---
    unified: dict | None = None


def extract_welded_witness(
    env: FTC.FullInferenceEnvelope,
    stmt: FTC.FullInferenceStatement,
    model_com: FMC.MoEModelCommitment,
    trace_com: FTC.FullTraceCommitment,
    dfa_tree: P2M.Poseidon2Tree | None = None,
    *,
    cot_tokens: list[int],
    hist_tokens: list[int] | None = None,
    stop_tokens: list[int] | None = None,
    prev_st_words: np.ndarray | None = None,
    next_st_words: np.ndarray | None = None,
    vis_dfa_states: list[int] | None = None,
    dfa_next_q: np.ndarray | None = None,
    dfa_accept_after: np.ndarray | None = None,
    claim_override: dict | None = None,
    B=None,
) -> FullInferenceWitness:
    """Deterministically extract ALL seed-drawn openings for `sp_emb`, `sp_attn_sub`, `sp_gen_out` & the deterministic
    `sp_vis_dfa` (`100%` of visible + stop tokens, plus `max_tokens == 0`), and attach the unified FFN / attention
    witness (`wit.unified`), from which `sp_ffn_sub` derives its own seed-drawn openings in-circuit.
    `claim_override` (white-box forgery tests only) maps `(t, l)` to a claimed routed expert set."""
    geom = model_com.geom
    menv = env.menv
    ss4 = np.array(stmt.spot_seed_fp4(), dtype=np.uint64)
    sys_toks = list(model_com.sys_tokens)
    hist_toks = [] if hist_tokens is None else [int(x) for x in hist_tokens]
    req_toks = list(stmt.req_tokens)
    cot_toks = list(cot_tokens)
    vis_toks = list(stmt.vis_tokens)
    if stop_tokens is not None:
        stop_toks = [int(x) for x in stop_tokens]
    elif int(stmt.finish_reason) == 0:
        stop_toks = [int(geom.eos_id)]
    elif int(stmt.finish_reason) == 2:
        stop_toks = [int(geom.tool_end_id)]
    else:
        stop_toks = []

    full_toks = sys_toks + hist_toks + req_toks + cot_toks + vis_toks + stop_toks

    n_prompt = len(sys_toks) + len(hist_toks) + len(req_toks)
    n_gen = len(cot_toks) + len(vis_toks) + len(stop_toks)
    has_gen = 1 if n_gen >= 1 else 0
    n_exec = n_prompt + n_gen - has_gen
    assert n_exec == trace_com.n_exec and n_gen == trace_com.n_gen and n_prompt >= 1

    prefill_cnt = n_prompt
    decode_start = n_prompt - 1
    decode_cnt = max(1, n_gen)

    n_st_w = env.n_st_anchor_blocks * P2M.WORDS_PER_PERM
    if prev_st_words is not None:
        pst_w = np.asarray(prev_st_words, dtype=np.uint64).reshape(n_st_w)
    else:
        pst_w = np.zeros(n_st_w, dtype=np.uint64)

    next_hist = hist_toks + req_toks + cot_toks + vis_toks + stop_toks
    if next_st_words is not None:
        nst_w = np.asarray(next_st_words, dtype=np.uint64).reshape(n_st_w)
    else:
        # Deterministic zero-salt fallback ONLY when caller constructed `stmt.st_new` with `salt = 0`
        nst_w = FTC.encode_state_anchor_words(
            stmt.st_prev_fp4(), stmt.model_id, stmt.trace_root, stmt.dfa_root,
            req_horner_digest_fp2=stmt.req_digest_fp2(), vis_horner_digest_fp2=stmt.vis_digest_fp2(),
            n_req=len(req_toks), n_vis=len(vis_toks),
            finish_reason=stmt.finish_reason, max_tokens=stmt.max_tokens,
            temperature_scaled=stmt.temperature_scaled, top_p_scaled=stmt.top_p_scaled, dfa_active=stmt.dfa_active,
            hist_blocks=env.hist_blocks, next_hist_tokens=next_hist, next_hist_salt_fp4=np.zeros(4, dtype=np.uint64),
        )

    cfg_sibs, cfg_dirs = model_com.open_cfg()
    dfa_seq = list(vis_toks)
    if int(stmt.dfa_active) == 0:
        vds = [0] * (len(dfa_seq) + 1)
        valw_vis = np.zeros(len(dfa_seq), dtype=np.uint8)
        vacc_vis = np.zeros(len(dfa_seq), dtype=np.uint8)
    elif vis_dfa_states is not None:
        vds = list(vis_dfa_states)
        valw_vis = np.array([1 if int(tk) != 0 else 0 for tk in dfa_seq], dtype=np.uint8)
        vacc_vis = valw_vis.copy()
    elif dfa_next_q is not None and dfa_accept_after is not None:
        from . import json_dfa as JD
        vds, valw_vis, vacc_vis = JD.eval_schema_dfa_trajectory(
            dfa_seq, dfa_next_q, dfa_accept_after, dfa_init_state=stmt.dfa_init_state,
        )
    else:
        vds, valw_vis, vacc_vis = eval_dfa_trajectory(
            dfa_seq, dfa_init_state=stmt.dfa_init_state, dfa_state_bits=env.dfa_state_bits,
        )

    # --- 1. `sp_emb` (`t_pad` deterministic 100% position-by-position bindings across `[0, n_exec)`) ---
    if env.m_emb != env.t_pad:
        raise ValueError(f"env.m_emb={env.m_emb} must equal env.t_pad={env.t_pad}")
    emb_slo = np.zeros(env.m_emb, dtype=np.int64)
    emb_modn = np.ones(env.m_emb, dtype=np.int64)
    emb_t = np.zeros(env.m_emb, dtype=np.int64)
    emb_tok = np.zeros(env.m_emb, dtype=np.int64)
    emb_st_open = []
    emb_row_open = []
    st0_open = trace_com.open_state(0, 0)
    er_cache: dict[int, dict] = {}
    for s in range(env.m_emb):
        t_v = s if s < n_exec else 0
        tk_v = int(full_toks[t_v])
        emb_t[s] = t_v
        emb_tok[s] = tk_v
        emb_st_open.append(trace_com.open_state(t_v, 0) if s < n_exec else st0_open)
        if tk_v not in er_cache:
            er_cache[tk_v] = model_com.open_embed_row(tk_v)
        emb_row_open.append(er_cache[tk_v])

    # --- 2. `sp_attn_sub` (`m_attn` draws: prefill + decode, 8-stride aligned) ---
    attn_slo = np.zeros(8 * env.m_attn, dtype=np.int64)
    attn_modn = np.ones(8 * env.m_attn, dtype=np.int64)
    attn_t = np.zeros(env.m_attn, dtype=np.int64)
    attn_l = np.zeros(env.m_attn, dtype=np.int64)
    attn_q_hd = np.zeros(env.m_attn, dtype=np.int64)
    attn_kv_hd = np.zeros(env.m_attn, dtype=np.int64)
    attn_tau_p = np.zeros(env.m_attn, dtype=np.int64)
    attn_u_q = np.zeros(env.m_attn, dtype=np.int64)
    attn_r_o = np.zeros(env.m_attn, dtype=np.int64)
    attn_st_q_open, attn_st_p_open, attn_norm_open = [], [], []
    attn_rope_q_open, attn_rope_p_open = [], []
    attn_wq_open, attn_wk_open, attn_wv_open, attn_wo_open = [], [], [], []
    attn_qlse_open, attn_kraw_open, attn_kv_pages_open = [], [], []
    attn_x_q = np.zeros((env.m_attn, menv.k_tile), dtype=np.int64)
    attn_x_p = np.zeros((env.m_attn, menv.k_tile), dtype=np.int64)
    attn_q_raw_hd = np.zeros((env.m_attn, menv.head_dim_max), dtype=np.int64)
    attn_k_raw_hd = np.zeros((env.m_attn, menv.head_dim_max), dtype=np.int64)
    attn_eqr_b = np.full(env.m_attn, FMC.SCALE_EXP_BIAS, dtype=np.int64)
    attn_ekr_b = np.full(env.m_attn, FMC.SCALE_EXP_BIAS, dtype=np.int64)
    attn_q_norm_hd = np.zeros((env.m_attn, menv.head_dim_max), dtype=np.int64)
    attn_k_norm_hd = np.zeros((env.m_attn, menv.head_dim_max), dtype=np.int64)
    attn_q_post_hd = np.zeros((env.m_attn, menv.head_dim_max), dtype=np.int64)
    attn_k_post_hd = np.zeros((env.m_attn, menv.head_dim_max), dtype=np.int64)
    attn_v_prod_sl = np.zeros((env.m_attn, menv.t_o), dtype=np.int64)
    attn_yo_obs = np.zeros((env.m_attn, menv.t_o), dtype=np.int64)

    n_hd_slices = geom.head_dim // menv.t_o
    n_dm_slices = geom.d_model // menv.t_o

    for s in range(env.m_attn):
        mn_t = prefill_cnt if s < (env.m_attn // 2) else decode_cnt
        w_t, _ = P2M.derive_spot_draw(ss4, 8 * s + 0, domain=FTC.DRAW_DOM_ATTN, B=B)
        slo_t = int(w_t) % mn_t
        t_a = slo_t if s < (env.m_attn // 2) else (decode_start + slo_t)

        w_l, _ = P2M.derive_spot_draw(ss4, 8 * s + 1, domain=FTC.DRAW_DOM_ATTN, B=B)
        l_a = int(w_l) % geom.n_layers

        w_qh, _ = P2M.derive_spot_draw(ss4, 8 * s + 2, domain=FTC.DRAW_DOM_ATTN, B=B)
        q_hd = int(w_qh) % geom.n_q_heads
        kv_hd = q_hd // geom.gqa_ratio

        w_tp, _ = P2M.derive_spot_draw(ss4, 8 * s + 3, domain=FTC.DRAW_DOM_ATTN, B=B)
        tau_p = int(w_tp) % (t_a + 1)

        w_uq, _ = P2M.derive_spot_draw(ss4, 8 * s + 4, domain=FTC.DRAW_DOM_ATTN, B=B)
        u_q = int(w_uq) % n_hd_slices

        w_ro, _ = P2M.derive_spot_draw(ss4, 8 * s + 5, domain=FTC.DRAW_DOM_ATTN, B=B)
        r_o = int(w_ro) % n_dm_slices

        for off_j, (sv, mv) in enumerate((
            (slo_t, mn_t), (l_a, geom.n_layers), (q_hd, geom.n_q_heads),
            (tau_p, t_a + 1), (u_q, n_hd_slices), (r_o, n_dm_slices), (0, 1), (0, 1),
        )):
            attn_slo[8 * s + off_j] = sv
            attn_modn[8 * s + off_j] = mv

        attn_t[s], attn_l[s], attn_q_hd[s], attn_kv_hd[s] = t_a, l_a, q_hd, kv_hd
        attn_tau_p[s], attn_u_q[s], attn_r_o[s] = tau_p, u_q, r_o

        attn_st_q_open.append(trace_com.open_state(t_a, l_a))
        attn_st_p_open.append(trace_com.open_state(tau_p, l_a))
        nrm_in = model_com.open_norm(2 * l_a)
        attn_norm_open.append(nrm_in)
        rp_q = model_com.open_rope(t_a)
        rp_p = model_com.open_rope(tau_p)
        attn_rope_q_open.append(rp_q)
        attn_rope_p_open.append(rp_p)

        wq_op = model_com.open_proj_tile(model_com.proj_leaf_idx(l_a, FMC.OP_Q, q_hd * n_hd_slices + u_q))
        wk_op = model_com.open_proj_tile(model_com.proj_leaf_idx(l_a, FMC.OP_K, kv_hd * n_hd_slices + u_q))
        wv_op = model_com.open_proj_tile(model_com.proj_leaf_idx(l_a, FMC.OP_V, kv_hd * n_hd_slices + u_q))
        wo_op = model_com.open_proj_tile(model_com.proj_leaf_idx(l_a, FMC.OP_O, r_o))
        attn_wq_open.append(wq_op)
        attn_wk_open.append(wk_op)
        attn_wv_open.append(wv_op)
        attn_wo_open.append(wo_op)
        ql_op = trace_com.open_qlse(t_a, l_a, q_hd)
        kr_op = trace_com.open_kraw(tau_p, l_a, kv_hd)
        attn_qlse_open.append(ql_op)
        attn_kraw_open.append(kr_op)
        attn_kv_pages_open.append([trace_com.open_kv_page(p, l_a, kv_hd) for p in range(env.n_kv_pages_max)])

        attn_x_q[s] = trace_com.x_attn_i16[t_a, l_a].astype(np.int64)
        attn_x_p[s] = trace_com.x_attn_i16[tau_p, l_a].astype(np.int64)

        hd = geom.head_dim
        ex_in = nrm_in["e_x_biased"] - FMC.SCALE_EXP_BIAS
        eq_n = nrm_in["e_q_biased"] - FMC.SCALE_EXP_BIAS
        ek_n = nrm_in["e_k_biased"] - FMC.SCALE_EXP_BIAS

        qr_f = trace_com.q_raw_f32[t_a, l_a, q_hd * hd:(q_hd + 1) * hd]
        kr_f = trace_com.k_raw_f32[tau_p, l_a, kv_hd * hd:(kv_hd + 1) * hd]
        attn_q_raw_hd[s] = ql_op["q_raw_hd"]
        attn_k_raw_hd[s] = kr_op["k_raw_hd"]
        attn_eqr_b[s] = ql_op["eqr_b"]
        attn_ekr_b[s] = kr_op["ekr_b"]
        if geom.has_qk_norm:
            rms_q = math.sqrt(float(np.mean(qr_f.astype(np.float64) ** 2)) + 1e-6)
            rms_k = math.sqrt(float(np.mean(kr_f.astype(np.float64) ** 2)) + 1e-6)
            qg_f = (qr_f.astype(np.float64) / rms_q) * (
                nrm_in["q_gamma"][:hd].astype(np.float64) / (math.sqrt(float(hd)) * math.ldexp(1.0, eq_n - 3))
            )
            kg_f = (kr_f.astype(np.float64) / rms_k) * (
                nrm_in["k_gamma"][:hd].astype(np.float64) / (math.sqrt(float(hd)) * math.ldexp(1.0, ek_n - 3))
            )
            attn_q_norm_hd[s, :hd] = np.clip(np.rint(qg_f * math.ldexp(1.0, eq_n)), -FMC.MAX_QUANT_MAG, FMC.MAX_QUANT_MAG).astype(np.int64)
            attn_k_norm_hd[s, :hd] = np.clip(np.rint(kg_f * math.ldexp(1.0, ek_n)), -FMC.MAX_QUANT_MAG, FMC.MAX_QUANT_MAG).astype(np.int64)
        else:
            attn_q_norm_hd[s] = attn_q_raw_hd[s]
            attn_k_norm_hd[s] = attn_k_raw_hd[s]

        attn_q_post_hd[s] = trace_com.q_post_i16[t_a, l_a, q_hd].astype(np.int64)
        if geom.has_qk_norm:
            # Exact RoPE output of `attn_k_norm_hd[s]` at `ek_n` (`norm_ek_biased`), welded to 14-bit `K_page[tau_p]` via `add_dyadic_pair_eq`!
            kn_ev = attn_k_norm_hd[s, :hd:2].astype(np.float64)
            kn_od = attn_k_norm_hd[s, 1:hd:2].astype(np.float64)
            cp_ev = rp_p["cos_q13"][:hd:2].astype(np.float64) / float(FMC.ROPE_SCALE)
            sp_ev = rp_p["sin_q13"][:hd:2].astype(np.float64) / float(FMC.ROPE_SCALE)
            kp_pair = np.empty(hd, dtype=np.float64)
            kp_pair[0::2] = kn_ev * cp_ev - kn_od * sp_ev
            kp_pair[1::2] = kn_od * cp_ev + kn_ev * sp_ev
            attn_k_post_hd[s, :hd] = np.clip(np.rint(kp_pair), -FMC.MAX_QUANT_MAG, FMC.MAX_QUANT_MAG).astype(np.int64)
        else:
            attn_k_post_hd[s] = trace_com.k_pages_i16[tau_p // FTC.KV_PAGE_TOKS, l_a, kv_hd, tau_p % FTC.KV_PAGE_TOKS].astype(np.int64)

        # `v_prod_sl` in `cen_q` units of `W_v @ x_p`, and `yo_obs` in `cen_q` units of `W_o @ o_attn`!
        ew_v = wv_op["ew_biased"] - FMC.SCALE_EXP_BIAS
        vf_sl = trace_com.v_raw_f32[tau_p, l_a, kv_hd * hd + u_q * menv.t_o:kv_hd * hd + (u_q + 1) * menv.t_o]
        attn_v_prod_sl[s] = np.rint(vf_sl.astype(np.float64) * math.ldexp(1.0, ew_v + ex_in - 10)).astype(np.int64)

        ew_o = wo_op["ew_biased"] - FMC.SCALE_EXP_BIAS
        eo_t = int(trace_com.eo_b[t_a, l_a]) - FMC.SCALE_EXP_BIAS
        of_sl = trace_com.o_proj_f32[t_a, l_a, r_o * menv.t_o:(r_o + 1) * menv.t_o]
        attn_yo_obs[s] = np.rint(of_sl.astype(np.float64) * math.ldexp(1.0, ew_o + eo_t - 10)).astype(np.int64)

    # --- 3. `sp_ffn_sub`: the unified FFN sublayer (`llm_v3_moe.compile_unified_moe_sublayer`) derives its own
    #        seed-drawn openings in-circuit from `wit.unified = {"mc", "trace"}` (attached below).

    # --- 4. `sp_gen_out` (`m_gen` draws across `[0, max(1, n_gen))`) ---
    gen_slo = np.zeros(env.m_gen, dtype=np.int64)
    gen_modn = np.full(env.m_gen, decode_cnt, dtype=np.int64)
    gen_g_idx = np.zeros(env.m_gen, dtype=np.int64)
    gen_open, gen_st_fin_open, gen_lm_open = [], [], []
    gen_x_final = np.zeros((env.m_gen, menv.k_tile), dtype=np.int64)

    dfa_tok_bits = env.dfa_tree_depth - env.dfa_state_bits
    fnorm_open = model_com.open_norm(2 * geom.n_layers)

    for g in range(env.m_gen):
        wg, _ = P2M.derive_spot_draw(ss4, g, domain=FTC.DRAW_DOM_GEN, B=B)
        pg = int(wg) % decode_cnt
        gen_slo[g] = pg
        gen_g_idx[g] = pg
        go = trace_com.open_gen(pg)
        gen_open.append(go)
        t_fin = n_prompt + pg - 1
        gen_st_fin_open.append(trace_com.open_state(t_fin, geom.n_layers))
        gen_lm_open.append(model_com.open_lm_row(go["gen_tok"]))
        gen_x_final[g] = trace_com.x_final_i16[pg].astype(np.int64)

    # --- 5. `sp_vis_dfa` (`max_dfa_vis` deterministic openings across `vis_tokens` when `dfa_active == 1`) ---
    m_vd = env.max_dfa_vis
    vis_dfa_allowed = np.zeros(m_vd, dtype=np.uint8)
    vis_dfa_accept = np.zeros(m_vd, dtype=np.uint8)
    vis_dfa_sibs = np.zeros((m_vd, env.dfa_tree_depth, 4), dtype=np.uint64)
    vis_dfa_dirs = np.zeros((m_vd, env.dfa_tree_depth), dtype=np.uint8)
    for v in range(m_vd):
        if int(stmt.dfa_active) == 1 and dfa_tree is not None and v < len(dfa_seq):
            st_v = int(vds[v])
            tk_v = int(dfa_seq[v])
            vis_dfa_allowed[v] = np.uint8(valw_vis[v])
            vis_dfa_accept[v] = np.uint8(vacc_vis[v])
            vis_dfa_sibs[v], vis_dfa_dirs[v] = dfa_tree.open((st_v << dfa_tok_bits) + tk_v)
        elif dfa_tree is not None and int(stmt.dfa_active) == 1:
            vis_dfa_sibs[v], vis_dfa_dirs[v] = dfa_tree.open(0)

    wit = FullInferenceWitness(
        geom=geom,
        sys_tokens=sys_toks,
        hist_tokens=hist_toks,
        req_tokens=req_toks,
        cot_tokens=cot_toks,
        vis_tokens=vis_toks,
        stop_tokens=stop_toks,
        prev_st_words=pst_w,
        next_st_words=nst_w,
        cfg_salt_fp4=model_com.cfg_salt_fp4,
        cfg_siblings=cfg_sibs,
        cfg_dir_bits=cfg_dirs,
        vis_dfa_states=vds,
        emb_draw_slo=emb_slo, emb_draw_modn=emb_modn, emb_t=emb_t, emb_tok=emb_tok,
        emb_st_open=emb_st_open, emb_row_open=emb_row_open,
        attn_draw_slo=attn_slo, attn_draw_modn=attn_modn,
        attn_t=attn_t, attn_l=attn_l, attn_q_hd=attn_q_hd, attn_kv_hd=attn_kv_hd,
        attn_tau_p=attn_tau_p, attn_u_q=attn_u_q, attn_r_o=attn_r_o,
        attn_st_q_open=attn_st_q_open, attn_st_p_open=attn_st_p_open,
        attn_norm_open=attn_norm_open, attn_rope_q_open=attn_rope_q_open, attn_rope_p_open=attn_rope_p_open,
        attn_wq_open=attn_wq_open, attn_wk_open=attn_wk_open, attn_wv_open=attn_wv_open, attn_wo_open=attn_wo_open,
        attn_qlse_open=attn_qlse_open, attn_kraw_open=attn_kraw_open, attn_kv_pages_open=attn_kv_pages_open,
        attn_x_q=attn_x_q, attn_x_p=attn_x_p,
        attn_q_raw_hd=attn_q_raw_hd, attn_k_raw_hd=attn_k_raw_hd,
        attn_eqr_b=attn_eqr_b, attn_ekr_b=attn_ekr_b,
        attn_q_norm_hd=attn_q_norm_hd, attn_k_norm_hd=attn_k_norm_hd,
        attn_q_post_hd=attn_q_post_hd, attn_k_post_hd=attn_k_post_hd,
        attn_v_prod_sl=attn_v_prod_sl, attn_yo_obs=attn_yo_obs,
        gen_draw_slo=gen_slo, gen_draw_modn=gen_modn, gen_g_idx=gen_g_idx,
        gen_open=gen_open, gen_st_fin_open=gen_st_fin_open, gen_fnorm_open=fnorm_open, gen_lm_open=gen_lm_open,
        gen_x_final=gen_x_final,
        vis_dfa_allowed=vis_dfa_allowed, vis_dfa_accept=vis_dfa_accept,
        vis_dfa_sibs=vis_dfa_sibs, vis_dfa_dirs=vis_dfa_dirs,
    )
    wit.unified = {"mc": model_com, "trace": trace_com}
    if claim_override is not None:
        wit.unified["claim_override"] = claim_override
    _patch_v_bias(wit)
    prepare_unified_attn_witness(env, wit)
    return wit


def build_synthetic_full_case(
    env: FTC.FullInferenceEnvelope,
    *,
    seed: int = 2026,
    n_layers: int = 2,
    d_model: int = 16,
    n_q_heads: int = 2,
    n_kv_heads: int = 1,
    head_dim: int = 8,
    d_ff: int = 80,
    v_eff: int = 48,
    eos_id: int = 41,
    has_qk_norm: bool = True,
    dfa_active: int = 1,
    finish_reason: int = 0,
    max_tokens_zero: bool = False,
    override_cot_tokens: list[int] | None = None,
    override_vis_tokens: list[int] | None = None,
    family: str | None = None,
    B=None,
) -> tuple[FMC.MoEModelCommitment, FTC.FullTraceCommitment, P2M.Poseidon2Tree | None, FTC.FullInferenceStatement,
           FullInferenceWitness]:
    """Genuine, 100% honest multi-layer dense Transformer case on the ONE unified circuit: a synthetic native `bf16`
    checkpoint (`synthetic_ckpt`, family `qwen3` with QK-Norm or `mistral` without) is committed by the production
    `MoEModelCommitment.build_from_safetensors`, executed by the reference engine (`unified_reference_forward`:
    QK-Norm, RoPE, full-prefix causal softmax + `LSE`, SwiGLU in the always-on dense slot), and turned into the
    trace / statement / witness.  Exercises `s_k >= 2` (`d_ff > k_tile`), `gqa_ratio >= 2`, `head_dim <=
    head_dim_max` and the private `eos_id`.  Returns `(mc, trace, dfa_tree, stmt, wit)`."""
    import tempfile
    from . import synthetic_ckpt as SC

    think_end_id = v_eff - 2
    sys_toks = [3, 5, 7]
    req_toks = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]  # spans > 1 KV page (`17` prompt toks!)
    if max_tokens_zero:
        finish_reason, dfa_active = 1, 0
        cot_toks, vis_toks, stop_toks = [], [], []
    elif finish_reason == 0:
        cot_toks, vis_toks, stop_toks = [25, 26, int(think_end_id)], [28, 29], [int(eos_id)]
    elif finish_reason == 2:
        cot_toks, vis_toks, stop_toks = [25, 26, int(think_end_id)], [28, 29], [int(v_eff - 1)]
    else:
        dfa_active = 0
        cot_toks, vis_toks, stop_toks = [25, 26, int(think_end_id)], [28, 29, 30], []
    if override_cot_tokens is not None:
        cot_toks = [int(x) for x in override_cot_tokens]
    if override_vis_tokens is not None:
        vis_toks = [int(x) for x in override_vis_tokens]
    fam = family or ("dense" if has_qk_norm else "mistral")
    geo = SC.SynthGeom(d_model=d_model, vocab=v_eff, n_layers=n_layers, n_q=n_q_heads, n_kv=n_kv_heads,
                       head_dim=head_dim, d_ff=d_ff, eos_id=eos_id)
    key = (fam, seed, geo, env.menv, env.max_layers, max(env.t_pad, 64))
    mc = _SYNTH_MC_CACHE.get(key)
    if mc is None:
        with tempfile.TemporaryDirectory(prefix="fpn_synth_") as td:
            ck = SC.write_ckpt(fam, Path(td) / fam, seed=seed, geom=geo)
            mc = FMC.MoEModelCommitment.build_from_safetensors(
                ck, env.menv, max_layers=env.max_layers, max_rope_pos=max(env.t_pad, 64), sys_tokens=sys_toks,
                think_end_id=think_end_id, tool_end_id=v_eff - 1, B=B)
        _SYNTH_MC_CACHE[key] = mc
    max_tok_v = len(vis_toks) if finish_reason == 1 else (len(vis_toks) + 8)
    trace, dfa_tree, stmt, wit, _fwd = build_unified_case(
        env, mc, req_tokens=req_toks, cot_tokens=cot_toks, vis_tokens=vis_toks, stop_tokens=stop_toks,
        finish_reason=finish_reason, dfa_active=dfa_active, max_tokens=max_tok_v, B=B)
    return mc, trace, dfa_tree, stmt, wit


_SYNTH_MC_CACHE: dict = {}


def record_hf_causal_lm_trace(
    model,
    env: FTC.FullInferenceEnvelope,
    model_com: FMC.MoEModelCommitment,
    *,
    prompt_ids: list[int],
    gen_tokens: list[int],
    B=None,
) -> FTC.FullTraceCommitment:
    """Engine record of a live dense HuggingFace `AutoModelForCausalLM` (`Qwen3-0.6B`, `Qwen3-4B`, Llama, ...) in
    native `bf16` `R32`: 100% genuine GPU forward tensors + genuine full-prefix FlashAttention `o` & `softmax_lse`,
    the engine's own producer projections and down-projection inputs -> the unified trace (ONE builder)."""
    import torch

    geom = model_com.geom
    nL = geom.n_layers
    hd = geom.head_dim
    n_prompt = len(prompt_ids)
    n_gen = len(gen_tokens)
    full_exec = list(prompt_ids) + list(gen_tokens[:-1])
    n_exec = len(full_exec)
    device = next(model.parameters()).device

    cap_in_norm = [None] * nL
    cap_post_norm = [None] * nL
    cap_q_raw = [None] * nL
    cap_k_raw = [None] * nL
    cap_v_raw = [None] * nL
    cap_o_in = [None] * nL
    cap_o_out = [None] * nL
    cap_down_in = [None] * nL
    cap_down_out = [None] * nL
    cap_final = [None, None]
    hooks = []

    for li, layer in enumerate(model.model.layers):
        def _hk_in(_m, a, out, i=li):
            cap_in_norm[i] = (a[0][0].detach().float().cpu().numpy(), out[0].detach().float().cpu().numpy())
        def _hk_post(_m, a, out, i=li):
            cap_post_norm[i] = (a[0][0].detach().float().cpu().numpy(), out[0].detach().float().cpu().numpy())
        def _hk_q(_m, _a, out, i=li):
            cap_q_raw[i] = out[0].detach().float().cpu().numpy()
        def _hk_k(_m, _a, out, i=li):
            cap_k_raw[i] = out[0].detach().float().cpu().numpy()
        def _hk_v(_m, _a, out, i=li):
            cap_v_raw[i] = out[0].detach().float().cpu().numpy()
        def _hk_o(_m, a, out, i=li):
            cap_o_in[i] = a[0][0].detach().float().cpu().numpy()
            cap_o_out[i] = out[0].detach().float().cpu().numpy()
        def _hk_d(_m, a, out, i=li):
            cap_down_in[i] = a[0][0].detach().float().cpu().numpy()
            cap_down_out[i] = out[0].detach().float().cpu().numpy()

        hooks.extend([
            layer.input_layernorm.register_forward_hook(_hk_in),
            layer.post_attention_layernorm.register_forward_hook(_hk_post),
            layer.self_attn.q_proj.register_forward_hook(_hk_q),
            layer.self_attn.k_proj.register_forward_hook(_hk_k),
            layer.self_attn.v_proj.register_forward_hook(_hk_v),
            layer.self_attn.o_proj.register_forward_hook(_hk_o),
            layer.mlp.down_proj.register_forward_hook(_hk_d),
        ])

    def _hk_fn(_m, a, out):
        cap_final[0] = a[0][0].detach().float().cpu().numpy()
        cap_final[1] = out[0].detach().float().cpu().numpy()
    hooks.append(model.model.norm.register_forward_hook(_hk_fn))

    import torch.nn.functional as F_nn
    cap_sdpa: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    orig_sdpa = F_nn.scaled_dot_product_attention

    def _capture_native_flash_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        k_eff = k.repeat_interleave(q.size(1) // k.size(1), dim=1) if (enable_gqa and q.size(1) != k.size(1)) else k
        v_eff = v.repeat_interleave(q.size(1) // v.size(1), dim=1) if (enable_gqa and q.size(1) != v.size(1)) else v
        is_c = bool(is_causal) or (attn_mask is not None)
        out, lse_k, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k_eff, v_eff, dropout_p=dropout_p, is_causal=is_c, return_debug_mask=False, scale=scale,
        )
        cap_sdpa.append((
            q[0].detach().permute(1, 0, 2).float().cpu().numpy(),
            k[0].detach().permute(1, 0, 2).float().cpu().numpy(),
            lse_k[0].detach().permute(1, 0).float().cpu().numpy(),
        ))
        return out

    F_nn.scaled_dot_product_attention = _capture_native_flash_sdpa
    try:
        with torch.no_grad():
            ids_t = torch.tensor([full_exec], device=device, dtype=torch.long)
            out_m = model(ids_t, use_cache=False)
            logits_gen_t = out_m.logits[0, n_prompt - 1:, :].float().cpu().numpy()
    finally:
        F_nn.scaled_dot_product_attention = orig_sdpa
        for hk in hooks:
            hk.remove()

    if len(cap_sdpa) != nL:
        raise RuntimeError(f"Expected {nL} native FlashAttention LSE captures, got {len(cap_sdpa)}")

    h_in_list = [cap_in_norm[li][0] for li in range(nL)] + [cap_final[0]]
    x_attn_list = [cap_in_norm[li][1] for li in range(nL)]
    h_mid_list = [cap_post_norm[li][0] for li in range(nL)]
    x_mlp_list = [cap_post_norm[li][1] for li in range(nL)]
    q_post_list = [cap_sdpa[li][0] for li in range(nL)]
    k_post_list = [cap_sdpa[li][1] for li in range(nL)]
    lse_list = [cap_sdpa[li][2] for li in range(nL)]

    gen_logits = np.array([float(logits_gen_t[g, int(gen_tokens[g])]) for g in range(n_gen)], dtype=np.float64)
    from . import unified_trace as UT
    rec = UT.EngineRecord(
        tokens=full_exec, n_prompt=n_prompt, gen_tokens=list(gen_tokens), h_in=h_in_list, h_mid=h_mid_list,
        o_attn=cap_o_in, lse=lse_list, x_attn=x_attn_list, x_mlp=x_mlp_list, q_raw=cap_q_raw, k_raw=cap_k_raw,
        v_raw=cap_v_raw, q_post=[q.reshape(q.shape[0], -1) for q in q_post_list],
        k_post=[k.reshape(k.shape[0], -1) for k in k_post_list], o_proj=cap_o_out,
        ffn=[{"ids": None, "a_routed": None, "a_shared": cap_down_in[li]} for li in range(nL)],
        x_final=cap_final[1], gen_logits=gen_logits if n_gen else None,
    )
    return UT.build_unified_trace(env, model_com, rec, UT.CommittedWeights(model_com), B=B)


# =====================================================================================================================
# Unified Dense / Sparse-MoE trace: slot-indexed FFN quadrant, reference engine, case builder
# =====================================================================================================================
def _from_pairs(arr: np.ndarray, head_dim: int) -> np.ndarray:
    """Inverse of `FMC.to_rotary_pairs` on the last axis (adjacent pairs -> Neox half-split)."""
    a = np.asarray(arr)
    half = head_dim // 2
    out = np.empty_like(a)
    out[..., :half] = a[..., 0::2]
    out[..., half:] = a[..., 1::2]
    return out


def _rope_pairs(x: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Adjacent-pair rotation in the committed layout: `x` (n, H, hd), `c` / `s` (n, hd) (pair-duplicated)."""
    out = np.empty_like(x)
    ce, se = c[:, None, 0::2], s[:, None, 0::2]
    xe, xo = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = xe * ce - xo * se
    out[..., 1::2] = xo * ce + xe * se
    return out


def _mla_layer_qkv(mc: FMC.MoEModelCommitment, li: int, xa: np.ndarray, rc_p: np.ndarray, rs_p: np.ndarray,
                   rms, attn_cheat: dict) -> tuple:
    """MLA (`attn_kind == 1`) projections of layer `li` in the committed per-head layout `[qk_nope | qk_rope pairs]`:
    `q = q_proj(x)` or `q_b(RMSNorm(q_a(x)))`; `[c_kv | k_pe] = kv_a(x)`; `[k_nope | v] = kv_b(RMSNorm(c_kv))`;
    `k = [k_nope | k_pe]` (k_pe shared by all heads); RoPE only on the `qk_rope` pairs (the committed table holds the
    identity on the nope coordinates).  Returns `(q_raw, k_raw, v_pad, q_post, k_post)` with `(n, H, hd)` shapes."""
    mm = mc.mla_matrices(li)
    n = xa.shape[0]
    nq = int(mc.cfg_vals["n_q_heads"])
    nope, rope, vh, kvl, hd = mm["nope"], mm["rope"], mm["v"], mm["kv_lora"], mm["head_dim"]
    kt = mc.menv.k_tile
    xin = np.zeros((n, kt))
    xin[:, :xa.shape[1]] = xa

    def _lat(x_lat):
        z = np.zeros((n, kt))
        z[:, :x_lat.shape[1]] = x_lat
        return z

    if "q_a" in mm:
        qa = xin @ mm["q_a"].T
        qan = rms(qa, mc.vec_values(FMC.VK_Q_A_LN, li)[:qa.shape[1]])
        q = _lat(qan) @ mm["q_b"].T
    else:
        q = xin @ mm["q"].T
    kva = xin @ mm["kv_a"].T
    ckv, kpe = kva[:, :kvl], kva[:, kvl:kvl + rope]
    ckvn = ckv if attn_cheat.get("mla_skip_kv_norm") else rms(ckv, mc.vec_values(FMC.VK_KV_A_LN, li)[:kvl])
    if attn_cheat.get("mla_tamper_latent"):
        ckvn = ckvn.copy()
        ckvn[:, 0] += 4.0 * float(np.max(np.abs(ckvn)))
    kvb = (_lat(ckvn) @ mm["kv_b"].T).reshape(n, nq, nope + vh)
    q3 = q.reshape(n, nq, hd)
    k3 = np.concatenate([kvb[..., :nope], np.broadcast_to(kpe[:, None, :], (n, nq, rope))], axis=-1)
    v3 = np.zeros((n, nq, hd))
    v3[..., :vh] = kvb[..., nope:]
    return q3, k3, v3, _rope_pairs(q3, rc_p, rs_p), _rope_pairs(k3, rc_p, rs_p)


def unified_reference_forward(mc: FMC.MoEModelCommitment, tokens: list[int], *, ffn_cheat: dict | None = None,
                              attn_cheat: dict | None = None, eps: float = 1e-6) -> dict:
    """Serving-engine float forward over `tokens` on the COMMITTED weights of a unified `MoEModelCommitment`
    (GQA attention with optional QK-Norm, q/k/v/o bias, per-layer sliding window, YaRN RoPE and attention sinks, OR
    DeepSeek / GLM MLA attention; dense MLP or sparse MoE FFN with shared experts).  Returns every tensor the trace
    commitment stores (HF head layout) plus the per-token FFN records `moe_rec[(t, l)]`.  For sink layers the stored
    `lse` is FlashAttention's `s_aux` convention `lse_tot = log(sum_tau exp(s_tau) + exp(sink))`.  `ffn_cheat` /
    `attn_cheat` model SELF-CONSISTENT degraded engines (every downstream layer and the emitted logits are recomputed
    from the degraded computation)."""
    from ..circuit import llm_v3_moe as MOE
    attn_cheat = attn_cheat or {}
    g = mc.geom
    is_mla = int(mc.cfg_vals["attn_kind"]) == 1
    nL, d, hd, nq, nkv = g.n_layers, g.d_model, g.head_dim, g.n_q_heads, g.n_kv_heads
    n = len(tokens)
    if n > int(mc.cfg_vals["max_rope_pos"]):
        raise ValueError("token positions exceed the committed RoPE table")
    e_emb = g.e_emb_biased - FMC.SCALE_EXP_BIAS
    emb = mc.embed_i16.astype(np.float64) * math.ldexp(1.0, -e_emb)
    rc_p = mc.rope_cos_q13[:n, :hd].astype(np.float64) / FMC.ROPE_SCALE
    rs_p = mc.rope_sin_q13[:n, :hd].astype(np.float64) / FMC.ROPE_SCALE
    if attn_cheat.get("drop_yarn_mscale"):
        # degraded engine: plain (un-concentrated) rotary cos / sin, i.e. YaRN `mscale` dropped
        r_off = int(mc.cfg_vals["qk_nope_head_dim"]) if is_mla else 0
        msc = float(rc_p[0, r_off]) if n else 1.0
        rc_p = rc_p.copy()
        rs_p = rs_p / msc
        rc_p[:, r_off:] /= msc
    rc = _from_pairs(rc_p, hd)
    rs = _from_pairs(rs_p, hd)
    sm_scale = (float(mc.cfg_vals["inv_sqrt_dh_q14"]) / 16384.0) if is_mla else 1.0 / math.sqrt(hd)
    h = emb[np.asarray(tokens, dtype=np.int64)].copy()
    out = {k: [] for k in ("x_attn", "q_raw", "k_raw", "v_raw", "q_post", "k_post", "o_attn", "lse", "o_proj",
                           "h_mid", "x_mlp")}
    out["h_in"] = [h.copy()]
    out["ffn"] = []
    moe_rec = {}

    def _rms(x, gam):
        x = np.asarray(x, dtype=np.float64)
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gam

    gqa = nq // nkv
    for li in range(nL):
        lm = mc.layer_meta[li]
        xa = _rms(h, mc.vec_values(FMC.VK_INPUT_LN, li)[:d])
        if is_mla:
            q3c, k3c, v3, qpc, kpc = _mla_layer_qkv(mc, li, xa, rc_p, rs_p, _rms, attn_cheat)
            # committed adjacent-pair layout -> HF half-split layout expected by the trace builder
            q3, k3, qp, kp = (_from_pairs(a, hd) for a in (q3c, k3c, qpc, kpc))
            qr, kr, vr = q3.reshape(n, nq * hd), k3.reshape(n, nkv * hd), v3.reshape(n, nkv * hd)
            am = {"o": mc.mla_matrices(li)["o"], "o_bias": None}
        else:
            am = mc.attn_matrices(li)
            for nm_p in attn_cheat.get("int4_proj", ()):          # degraded engine: int4 single projection(s)
                am = dict(am)
                am[nm_p] = MOE._int4_requant(am[nm_p])
            Wq = _from_pairs(am["q"].reshape(nq, hd, -1).swapaxes(1, 2), hd).swapaxes(1, 2).reshape(nq * hd, -1)
            Wk = _from_pairs(am["k"].reshape(nkv, hd, -1).swapaxes(1, 2), hd).swapaxes(1, 2).reshape(nkv * hd, -1)
            if attn_cheat.get("omit_qkv_bias"):                  # degraded engine: q/k/v bias dropped
                am = dict(am, q_bias=None, k_bias=None, v_bias=None)
            bq = None if am["q_bias"] is None else _from_pairs(am["q_bias"].reshape(nq, hd), hd).reshape(-1)
            bk = None if am["k_bias"] is None else _from_pairs(am["k_bias"].reshape(nkv, hd), hd).reshape(-1)
            xin = np.zeros((n, Wq.shape[1]))
            xin[:, :d] = xa
            qr = xin @ Wq.T + (0 if bq is None else bq)
            kr = xin @ Wk.T + (0 if bk is None else bk)
            vr = xin @ am["v"].T + (0 if am["v_bias"] is None else am["v_bias"])
            q3, k3, v3 = qr.reshape(n, nq, hd), kr.reshape(n, nkv, hd), vr.reshape(n, nkv, hd)
            qn_g = mc.vec_values(FMC.VK_Q_NORM, li)
            if qn_g is not None:
                q3 = _rms(q3, _from_pairs(qn_g[:hd], hd))
                k3 = _rms(k3, _from_pairs(mc.vec_values(FMC.VK_K_NORM, li)[:hd], hd))

            def _rope(x):
                x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
                c1, s1 = rc[:, None, :hd // 2], rs[:, None, :hd // 2]
                return np.concatenate([x1 * c1 - x2 * s1, x2 * c1 + x1 * s1], axis=-1)

            qp, kp = _rope(q3), _rope(k3)
        win = int(attn_cheat.get("window_override", lm["attn_win"]))   # degraded engine: widened / shrunk window
        sinks = mc.vec_values(FMC.VK_SINKS, li) if lm["has_sink"] else None
        if attn_cheat.get("drop_sink") and sinks is not None:
            sinks = None
        if attn_cheat.get("sink_shift") and sinks is not None:      # degraded engine: tampered sink logits
            sinks = np.asarray(sinks, dtype=np.float64) + float(attn_cheat["sink_shift"])
        trunc = int(attn_cheat.get("truncate_ctx", 0))
        oa = np.zeros((n, nq, hd))
        lse = np.zeros((n, nq))
        for t in range(n):
            lo = max(0, t - win + 1) if win else 0
            if trunc:
                lo = max(lo, t - trunc + 1)
            for qh in range(nq):
                kvh = qh // gqa
                sc = (kp[lo:t + 1, kvh] @ qp[t, qh]) * sm_scale
                mx = float(np.max(sc))
                ex = np.exp(sc - mx)
                z = float(np.sum(ex))
                lse_keys = mx + math.log(z)
                p = ex / z
                lse[t, qh] = lse_keys
                if sinks is not None:
                    p = p / (1.0 + math.exp(float(sinks[qh]) - lse_keys))
                    lse[t, qh] = float(np.logaddexp(lse_keys, float(sinks[qh])))     # FA `s_aux`: lse_tot
                oa[t, qh] = p @ v3[lo:t + 1, kvh]
        skip = li in set(attn_cheat.get("skip_layers", ()))     # degraded engine: layer bypassed entirely
        if skip:
            oa = np.zeros_like(oa)
        oa2 = oa.reshape(n, nq * hd)
        oin = np.zeros((n, am["o"].shape[1]))
        oin[:, :nq * hd] = oa2
        yo = oin @ am["o"].T + (0 if am["o_bias"] is None else am["o_bias"])
        if skip:
            yo = np.zeros_like(yo)
        h_mid = h + yo
        xm = _rms(h_mid, mc.vec_values(FMC.VK_POST_LN, li)[:d])
        ex_post = int(mc.norm_ex_biased[2 * li + 1])
        h_next = np.zeros_like(h_mid)
        k_l = int(lm["top_k"]) if lm["is_moe"] else 0
        ids_l = np.full((n, max(1, k_l)), -1, dtype=np.int64)
        a_r = np.zeros((n, max(1, k_l), int(lm["d_ffe"]) if lm["is_moe"] else 1), dtype=np.float32)
        a_s = np.zeros((n, int(lm["d_ffs"])), dtype=np.float32) if lm["has_shared"] else None
        for t in range(n):
            rec = MOE.moe_reference_forward(mc, li, xm[t], ex_post, ffn_cheat)
            rec["ffn_in"] = (np.asarray(xm[t], dtype=np.float64), ex_post)   # the engine's own sublayer input (audits)
            if skip:                                             # bypassed FFN: zero intermediates, zero update
                rec = dict(rec, y=np.zeros_like(rec["y"]),
                           slots={j: dict(sl, a=np.zeros_like(sl["a"])) for j, sl in rec["slots"].items()})
            moe_rec[(t, li)] = rec
            h_next[t] = h_mid[t] + rec["y"]
            for j, sl in rec["slots"].items():
                if j == FMC.MOE_SHARED_SLOT:
                    a_s[t] = sl["a"][:a_s.shape[1]]
                elif k_l:
                    ids_l[t, j] = int(sl["expert"])
                    a_r[t, j] = sl["a"][:a_r.shape[2]]
        out["ffn"].append({"ids": ids_l if k_l else None, "a_routed": a_r if k_l else None,
                           "a_shared": a_s if (a_s is not None and not (ffn_cheat or {}).get("zero_shared")) else None})
        for k, v in (("x_attn", xa), ("q_raw", qr), ("k_raw", kr), ("v_raw", vr), ("q_post", qp), ("k_post", kp),
                     ("o_attn", oa2), ("lse", lse), ("o_proj", yo), ("h_mid", h_mid), ("x_mlp", xm)):
            out[k].append(np.asarray(v, dtype=np.float32))
        h = h_next
        out["h_in"].append(h.astype(np.float32))
    out["h_in"][0] = out["h_in"][0].astype(np.float32)
    out["x_final"] = _rms(h, mc.vec_values(FMC.VK_FINAL_NORM, nL)[:d]).astype(np.float32)
    out["lm_head"] = mc.lm_head_i16.astype(np.float64) * math.ldexp(1.0, -(g.e_lm_biased - FMC.SCALE_EXP_BIAS))
    out["moe_rec"] = moe_rec
    return out


def build_unified_trace(env: FTC.FullInferenceEnvelope, mc: FMC.MoEModelCommitment, fwd: dict, *, n_prompt: int,
                        gen_tokens: list[int], ffn_cheat: dict | None = None, salt_seed: bytes | None = None,
                        B=None) -> FTC.FullTraceCommitment:
    """Full unified `FullTraceCommitment` of a reference / self-consistently degraded engine forward `fwd`
    (`unified_reference_forward`), through the ONE trace builder (`unified_trace.build_unified_trace`)."""
    from . import unified_trace as UT
    rec = UT.record_from_reference(fwd, mc, n_prompt=n_prompt, gen_tokens=gen_tokens, ffn_cheat=ffn_cheat)
    return UT.build_unified_trace(env, mc, rec, UT.CommittedWeights(mc), salt_seed=salt_seed, B=B)


def _patch_v_bias(wit: "FullInferenceWitness") -> None:
    """Biased `W_v` tiles: the GEMM observation is the exact integer centre (bias re-added in-circuit from the leaf)."""
    for s, wv_op in enumerate(wit.attn_wv_open):
        if int(wv_op.get("eb_biased", 0)) == 0:
            continue
        cen = np.asarray(wv_op["w_tile"], dtype=np.int64) @ np.asarray(wit.attn_x_p[s], dtype=np.int64)
        wit.attn_v_prod_sl[s] = cen // 1024
    for s, wo_op in enumerate(wit.attn_wo_open):
        if int(wo_op.get("eb_biased", 0)) == 0:
            continue
        cen = np.asarray(wo_op["w_tile"], dtype=np.int64) @ np.asarray(wit.attn_st_q_open[s]["o_attn"], dtype=np.int64)
        wit.attn_yo_obs[s] = cen // 1024


def _rms_int(h: np.ndarray, gam: np.ndarray) -> np.ndarray:
    """Exact integer image of `llm_v3_gadgets.add_positive_rmsnorm_check`: `x = round(h * rlo * gamma / 2^20)` with
    `rlo = floor(2^16 / sqrt(floor(sum h^2 / 2^14)))` (the gadget's positive-root reciprocal square root)."""
    h = np.asarray(h, dtype=np.int64)
    g = np.asarray(gam, dtype=np.int64)
    nsq = int(np.sum(h * h))
    ru = max(1, nsq // (1 << 14))
    sq = 1 << 32
    lo = math.isqrt(sq // ru)
    while (lo + 1) * (lo + 1) * ru <= sq:
        lo += 1
    while lo * lo * ru > sq:
        lo -= 1
    num = h * lo * g
    return np.sign(num) * ((np.abs(num) + (1 << 19)) >> 20)


def _canon_exp_b(real: np.ndarray, max_mag: int = 8191, lo_b: int = 40, hi_b: int = 88) -> int:
    mx = float(np.max(np.abs(real))) if real.size else 0.0
    if mx <= 0.0:
        return hi_b
    e = int(math.floor(math.log2(max_mag / mx))) + FMC.SCALE_EXP_BIAS
    e = max(lo_b, min(hi_b, e))
    while e > lo_b and float(np.max(np.abs(np.rint(real * math.ldexp(1.0, e - FMC.SCALE_EXP_BIAS))))) > max_mag:
        e -= 1
    return e


def _dyad(b: np.ndarray, e_b: int, e_a: int) -> np.ndarray:
    b = np.asarray(b, dtype=np.int64)
    if e_a >= e_b:
        return b << (e_a - e_b)
    sh = e_b - e_a
    return np.sign(b) * ((np.abs(b) + (1 << (sh - 1))) >> sh)


def prepare_unified_attn_witness(env: FTC.FullInferenceEnvelope, wit: "FullInferenceWitness") -> dict:
    """Unified attention witness (idempotent; stored as `wit.unified["attn"]`) for ONE circuit over GQA and MLA.

    For EVERY family it derives the two gated latent pipelines of the unified attention circuit (`kv`: `W_kv_a @ x_p`
    -> `RMSNorm(c_kv, kv_a_layernorm)`; `q`: `W_q_a @ x_q` -> `RMSNorm(q_a_layernorm)`), each over the envelope-fixed
    `menv.mla_lat_tiles(.)` row tiles (inactive / non-MLA tiles open a fixed dummy attention tile and are gated off).
    For MLA (`attn_kind == 1`) it re-opens the producer tiles: the K slice `u_q` comes from `kv_b` (`qk_nope` rows,
    input `c_kv_norm`) or from the `kv_a` `k_pe` rows (input `x_p`), the V slice from `kv_b` (input `c_kv_norm`), and
    replaces `v_prod_sl` by the exact `W @ c_kv_norm` GEMM centre."""
    u = wit.unified
    if u.get("attn") is not None:
        return u["attn"]
    mc = u["mc"]
    menv = env.menv
    t_o, kt = menv.t_o, menv.k_tile
    c = mc.cfg_vals
    g = mc.geom
    m_at = env.m_attn
    is_mla = int(c["attn_kind"]) == 1
    ql = int(c["q_lora_rank"]) if is_mla else 0
    kvl = int(c["kv_lora_rank"]) if is_mla else 0
    nope = int(c["qk_nope_head_dim"]) if is_mla else 0
    vhd = int(c["v_head_dim"]) if is_mla else g.head_dim
    n_sl = g.head_dim // t_o
    nope_sl, v_sl, kvb_st = nope // t_o, vhd // t_o, (nope + vhd) // t_o
    lat_sl = {"kv": kvl // t_o, "q": ql // t_o}
    n_lat = {"kv": menv.mla_lat_tiles("kv"), "q": menv.mla_lat_tiles("q")}
    if is_mla and (nope % t_o or vhd % t_o or kvl % t_o or ql % t_o):
        raise ValueError("MLA head / latent dims must be multiples of t_o")
    for w in ("kv", "q"):
        if lat_sl[w] > n_lat[w]:
            raise ValueError(f"MLA {w}_lora_rank exceeds the envelope (menv.mla_{w}_lat_max)")
    gate = {"kv": int(is_mla), "q": int(ql > 0)}
    out = {"is_mla": int(is_mla), "has_ql": gate["q"], "nope_sl": nope_sl, "v_sl": v_sl, "kvb_st": kvb_st,
           "lat_sl": lat_sl, "n_lat": n_lat, "is_nope": np.zeros(m_at, np.int64), "ivp": np.zeros(m_at, np.int64)}
    lat = {w: {"opens": [], "cen": [], "e_b": np.zeros(m_at, np.int64), "h": np.zeros((m_at, kt), np.int64),
               "vopen": [], "xn": np.zeros((m_at, kt), np.int64), "e_xn_b": np.zeros(m_at, np.int64),
               "act": np.zeros((m_at, n_lat[w]), np.int64)} for w in ("kv", "q")}
    x_in = {"kv": wit.attn_x_p, "q": wit.attn_x_q}
    for s in range(m_at):
        li = int(wit.attn_l[s])
        lm = mc.layer_meta[li]
        base = int(lm["attn_base"])
        ex_in_b = int(wit.attn_norm_open[s]["e_x_biased"])
        for w, off_f, vk in (("kv", "kv_a_off", FMC.VK_KV_A_LN), ("q", "q_a_off", FMC.VK_Q_A_LN)):
            L = lat[w]
            opens = []
            real = np.zeros(n_lat[w] * t_o)
            cens = []
            for i in range(n_lat[w]):
                act = int(gate[w] and i < lat_sl[w])
                L["act"][s, i] = act
                op = mc.open_tile(base + int(lm[off_f]) + i if act else base)
                opens.append(op)
                cen = (np.asarray(op["w_tile"], np.int64) @ np.asarray(x_in[w][s], np.int64)) // 1024
                cens.append(cen)
                e_cen = int(op["ew_biased"]) + ex_in_b - FMC.SCALE_EXP_BIAS - 10
                if act:
                    real[i * t_o:(i + 1) * t_o] = cen * math.ldexp(1.0, -(e_cen - FMC.SCALE_EXP_BIAS))
            e_b = _canon_exp_b(real) if gate[w] else FMC.SCALE_EXP_BIAS
            h = np.zeros(kt, np.int64)
            for i in range(n_lat[w]):
                if L["act"][s, i]:
                    e_cen = int(opens[i]["ew_biased"]) + ex_in_b - FMC.SCALE_EXP_BIAS - 10
                    h[i * t_o:(i + 1) * t_o] = _dyad(cens[i], e_cen, e_b)
            vi = mc.vec_rms_idx[(vk, li)] if gate[w] else int(c["final_norm_vec_idx"])
            vop = mc.open_vec(vi)
            L["opens"].append(opens)
            L["cen"].append(np.stack(cens))
            L["e_b"][s], L["h"][s] = e_b, h
            L["vopen"].append(vop)
            L["xn"][s] = _rms_int(h, vop["vals"]) if gate[w] else h
            L["e_xn_b"][s] = int(vop["e_biased"]) if gate[w] else ex_in_b
        if is_mla:
            uq, kvh = int(wit.attn_u_q[s]), int(wit.attn_kv_hd[s])
            isn = int(uq < nope_sl)
            ivp = int(uq >= v_sl)
            out["is_nope"][s], out["ivp"][s] = isn, ivp
            wk_leaf = base + (int(lm["kv_b_off"]) + kvh * kvb_st + uq if isn
                              else int(lm["kv_a_off"]) + lat_sl["kv"] + uq - nope_sl)
            wv_leaf = base + int(lm["kv_b_off"]) + kvh * kvb_st + nope_sl + (0 if ivp else uq)
            wit.attn_wk_open[s] = mc.open_tile(wk_leaf)
            wit.attn_wv_open[s] = mc.open_tile(wv_leaf)
            wv = np.asarray(wit.attn_wv_open[s]["w_tile"], np.int64)
            wit.attn_v_prod_sl[s] = (wv @ lat["kv"]["xn"][s]) // 1024
    out["lat"] = lat
    # GEMM inputs (and their exponents) of the W_q / W_k / W_v producer tiles
    isl = out["is_nope"] * out["is_mla"]
    out["x_qin"] = np.where(gate["q"] == 1, lat["q"]["xn"], wit.attn_x_q)
    out["x_kin"] = np.where(isl[:, None] == 1, lat["kv"]["xn"], wit.attn_x_p)
    out["x_vin"] = lat["kv"]["xn"] if is_mla else np.asarray(wit.attn_x_p)
    ex_in = np.array([int(o["e_x_biased"]) for o in wit.attn_norm_open], np.int64)
    out["ex_qin"] = np.where(gate["q"] == 1, lat["q"]["e_xn_b"], ex_in)
    out["ex_kin"] = np.where(isl == 1, lat["kv"]["e_xn_b"], ex_in)
    out["ex_vin"] = lat["kv"]["e_xn_b"] if is_mla else ex_in
    u["attn"] = out
    return out


def build_unified_case(env: FTC.FullInferenceEnvelope, mc: FMC.MoEModelCommitment, *, req_tokens: list[int],
                       cot_tokens: list[int], vis_tokens: list[int], stop_tokens: list[int], finish_reason: int = 0,
                       dfa_active: int = 0, max_tokens: int | None = None, ffn_cheat: dict | None = None,
                       attn_cheat: dict | None = None, c_ext: bytes = bytes.fromhex("a1b2c3d4" * 8), B=None,
                       fwd: dict | None = None, trace=None):
    """Honest (or SELF-CONSISTENTLY cheated) end-to-end unified case: engine forward -> trace -> statement
    (`challenge_mode = 1`, post-commit `c_ext`) -> witness.  Returns `(trace, dfa_tree, stmt, wit, fwd)`.
    `fwd` / `trace` from an earlier call (same tokens and cheat) re-run only the post-commit part: an independent
    `c_ext` challenge against the SAME committed execution."""
    sys_toks = list(mc.sys_tokens)
    full = sys_toks + list(req_tokens) + list(cot_tokens) + list(vis_tokens) + list(stop_tokens)
    n_prompt = len(sys_toks) + len(req_tokens)
    gen = list(cot_tokens) + list(vis_tokens) + list(stop_tokens)
    n_exec = n_prompt if not gen else len(full) - 1
    if fwd is None:
        fwd = unified_reference_forward(mc, full[:n_exec], ffn_cheat=ffn_cheat, attn_cheat=attn_cheat)
    if trace is None:
        trace = build_unified_trace(env, mc, fwd, n_prompt=n_prompt, gen_tokens=gen, ffn_cheat=ffn_cheat, B=B)
    dfa_tree = build_dfa_tree(env, B=B) if dfa_active else None
    dfa_root = tuple(int(x) for x in dfa_tree.root) if dfa_tree is not None else (0, 0, 0, 0)
    st_prev_b = bytes(32)
    st_prev_fp4 = FTC.FullInferenceStatement._bytes32_to_fp4(st_prev_b)
    max_tok = (len(vis_tokens) + 8) if max_tokens is None else int(max_tokens)

    def _d2(toks):
        hb = FTC.hash_token_seq(toks)
        return (int.from_bytes(hb[0:8], "little") % FMC.P, int.from_bytes(hb[8:16], "little") % FMC.P)

    st_new_fp4, next_st_w = FTC.compute_st_new_fp4(
        st_prev_fp4, mc.model_id, trace.trace_root, dfa_root, req_horner_digest_fp2=_d2(req_tokens),
        vis_horner_digest_fp2=_d2(vis_tokens), n_req=len(req_tokens), n_vis=len(vis_tokens),
        finish_reason=finish_reason, max_tokens=max_tok, temperature_scaled=39322, top_p_scaled=996147,
        dfa_active=dfa_active, hist_blocks=env.hist_blocks, next_hist_tokens=list(req_tokens) + gen,
        return_words=True, B=B)
    stmt = FTC.FullInferenceStatement(
        challenge_mode=1, model_id=mc.model_id, trace_root=trace.trace_root, dfa_root=dfa_root, st_prev=st_prev_b,
        st_new=FTC.FullInferenceStatement._root_bytes(st_new_fp4), nonce_c=bytes.fromhex("11223344" * 4),
        nonce_s=bytes.fromhex("55667788" * 4), req_tokens=list(req_tokens), vis_tokens=list(vis_tokens),
        finish_reason=finish_reason, max_tokens=max_tok, temperature_scaled=39322, top_p_scaled=996147,
        dfa_active=dfa_active, dfa_init_state=0, c_ext=c_ext)
    wit = extract_welded_witness(env, stmt, mc, trace, dfa_tree, cot_tokens=list(cot_tokens),
                                 stop_tokens=list(stop_tokens), next_st_words=next_st_w, B=B)
    return trace, dfa_tree, stmt, wit, fwd


# =====================================================================================================================
# Compact (frozen) unified witness: record every opening the ONE circuit reads, replay it without mc / trace
# =====================================================================================================================
def _hkey(k):
    if isinstance(k, tuple):
        return tuple(_hkey(x) for x in k)
    if isinstance(k, slice):
        return ("s", k.start, k.stop, k.step)
    if isinstance(k, (np.integer,)):
        return int(k)
    if isinstance(k, np.ndarray):
        return ("a", k.dtype.str, k.shape, k.tobytes())
    return k


class _RecArray:
    def __init__(self, arr, log):
        self._a, self._log = arr, log
        self.shape, self.dtype = getattr(arr, "shape", None), getattr(arr, "dtype", None)

    def __getitem__(self, k):
        v = self._a[k]
        self._log[_hkey(k)] = np.array(v, copy=True) if isinstance(v, np.ndarray) else v
        return v

    def __len__(self):
        return len(self._a)


class _RepArray:
    def __init__(self, log, shape, dtype):
        self._log, self.shape, self.dtype = log, shape, dtype

    def __getitem__(self, k):
        return self._log[_hkey(k)]

    def __len__(self):
        return int(self.shape[0])


class _RecObj:
    """Recording proxy: method calls are memoised by arguments, arrays record the exact indices read, small plain
    attributes (dataclasses, dicts of scalars, lists) are copied by value."""

    _PLAIN = (int, float, str, bytes, bool, tuple, type(None))

    def __init__(self, obj, log: dict):
        object.__setattr__(self, "_o", obj)
        object.__setattr__(self, "_log", log)

    def __getattr__(self, name):
        log, obj = self._log, self._o
        v = getattr(obj, name)
        if isinstance(v, np.ndarray) and v.size > 4096:
            sub = log.setdefault(("arr", name), {"shape": v.shape, "dtype": v.dtype, "items": {}})
            return _RecArray(v, sub["items"])
        if hasattr(v, "__getitem__") and type(v).__name__ in ("_LazyRec", "_LazyLayerTileStore", "_TrimmedTileStore"):
            sub = log.setdefault(("arr", name), {"shape": (len(v),) if hasattr(v, "__len__") else None,
                                                 "dtype": None, "items": {}})
            return _RecArray(v, sub["items"])
        if callable(v) and not isinstance(v, type):
            def _call(*a, **kw):
                key = ("call", name, _hkey(tuple(a)), _hkey(tuple(sorted(kw.items()))))
                r = v(*a, **kw)
                log[key] = r
                return r
            return _call
        if name in ("tree",) or (hasattr(v, "open") and hasattr(v, "depth")):
            return _RecObj(v, log.setdefault(("obj", name), {}))
        log[("val", name)] = v
        return v


def _deep_eq(a, b) -> bool:
    """Structural equality of replay logs (arrays by dtype / shape / value, containers element-wise)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                and a.shape == b.shape and bool(np.array_equal(a, b)))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_deep_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_deep_eq(x, y) for x, y in zip(a, b))
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return type(a) is type(b) and _deep_eq(vars(a), vars(b))
    return bool(a == b)


class _RepObj:
    def __init__(self, log: dict):
        object.__setattr__(self, "_log", log)

    def __eq__(self, other):            # replay logs are equal iff they replay identically (exact NI job round trip)
        return isinstance(other, _RepObj) and _deep_eq(self._log, other._log)

    __hash__ = None

    def __getattr__(self, name):
        log = self._log
        if ("arr", name) in log:
            sub = log[("arr", name)]
            return _RepArray(sub["items"], sub["shape"], sub["dtype"])
        if ("obj", name) in log:
            return _RepObj(log[("obj", name)])
        if ("val", name) in log:
            return log[("val", name)]

        def _call(*a, **kw):
            return log[("call", name, _hkey(tuple(a)), _hkey(tuple(sorted(kw.items()))))]
        return _call

    def __getstate__(self):
        return dict(self._log)

    def __setstate__(self, st):
        object.__setattr__(self, "_log", st)


def freeze_unified_witness(env: FTC.FullInferenceEnvelope, stmt, wit: "FullInferenceWitness") -> "FullInferenceWitness":
    """Replace `wit.unified = {mc, trace}` by compact replay objects holding EXACTLY the openings / values the ONE
    circuit reads for this statement (the seed-drawn FFN / attention-extension openings), so a one-shot `NI` job ships
    MBs instead of the multi-GiB commitment and trace.  Replay is bit-identical (memoised by call arguments)."""
    from ..circuit import dsl as Z
    from ..circuit import llm_v3 as LV3
    import copy as _copy
    log_mc, log_tr = {}, {}
    w_rec = _copy.copy(wit)
    w_rec.unified = dict(wit.unified, mc=_RecObj(wit.unified["mc"], log_mc), trace=_RecObj(wit.unified["trace"], log_tr))
    old = Z.FORCE
    try:
        LV3._compile_llm_v3_circuit_only(env, stmt, w_rec, engine=None, _desc_only=False)
    finally:
        Z.FORCE = old
    out = _copy.copy(wit)
    out.unified = dict(wit.unified, mc=_RepObj(log_mc), trace=_RepObj(log_tr))
    return out
