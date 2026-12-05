#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-End Dual-Verifier Tests for Welded Full-Checkpoint `LLM_INFERENCE_V2` (`llm_v3.py`).

Verifies on CPU via BOTH zero-dependency Rust `fpn-verify` AND detached pure-Python `fpn_verify_ref`:
  1. Honest multi-layer Transformer (`s_k_down = 2`, `gqa_ratio = 2`, `head_dim = 8 < 16`,
     `QK-Norm`, `RoPE`, full-prefix causal `LSE` + `o_attn`, `SwiGLU`, `EMB`, `h_L -> final_norm -> lm_head`,
     and private `stop_tokens = [eos_id]` with `0` `eos_id` in `vis_tokens` or `pub.bin`) -> `VERIFIED`;
  2. Cross-geometry & private-`eos_id` invariance + `compile_llm_v3_descriptor_and_root` byte-identity;
  3. Multi-Turn `Turn 0 -> Turn 1` (`has_prev_st = 1`, salted `St_prev -> St_new` + private `is_hist` RLC):
     Turn 1 `req_tokens` & `pub.bin` contain **ZERO** tokens of Turn 0's hidden `cot_tokens`!
  4. Early `tool_use` (`finish_reason = 2`, private `stop_tokens = [tool_end_id]`, `0` `tool_end_id` in `pub.bin`);
  5. Witness-only (`Z.FORCE = True`) & statement forgeries across every welded boundary -> `REJECTED`.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "prover", ROOT / "serve", ROOT / "verifier" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fpn_verify_ref import relation2 as VR2  # noqa: E402
from prover.fpn_prover.backend import cuda_engine as CE  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402

SMALL_ENV = FTC.FullInferenceEnvelope(
    menv=FMC.ModelEnvelope(
        t_o=4, k_tile=64, head_dim_max=16, s_k_max=2, weight_tree_depth=10, sys_blocks=1,
    ),
    tok_bits=7,
    t_pad=32,
    max_q_heads=32,
    trace_tree_depth=13,
    dfa_tree_depth=9,
    dfa_state_bits=2,
    m_emb=32,
    m_attn=2,
    m_mlp=2,
    m_gen=2,
    hist_blocks=4,
)


def _cpu_eng():
    import os
    if os.environ.get("FPN_GPU") == "1":
        try:
            return CE.CudaEngine()
        except Exception:
            pass
    try:
        return CE.HostEngine()
    except Exception:
        return None


def test_llm_v3_honest_cross_geometry_same_root_multiturn_and_tool_use():
    pytest.importorskip("torch")
    eng = _cpu_eng()
    # Zero-trust client descriptor compilation MUST match prover `desc.bin` & `circuit_root` byte-for-byte!
    cli_desc, cli_root = LV3.compile_llm_v3_descriptor_and_root(SMALL_ENV)

    # Model A: Qwen3-like (2L, d=16, hd=8 < 16, gqa=2, d_ff=80 -> s_k_down=2, has_qk_norm=True, eos=41)
    mc_a, tc_a, dt_a, stmt_a, wit_a = FW.build_synthetic_full_case(
        SMALL_ENV, seed=101, n_layers=2, d_model=16, n_q_heads=2, n_kv_heads=1,
        head_dim=8, d_ff=80, v_eff=48, eos_id=41, has_qk_norm=True, finish_reason=0,
    )
    assert mc_a.geom.eos_id not in stmt_a.vis_tokens
    assert int(mc_a.geom.eos_id).to_bytes(4, "little") not in stmt_a.public_inputs_bytes()
    art_a = LV3.compile_and_prove_llm_v3(SMALL_ENV, stmt_a, wit_a, engine=eng, queries=128)
    assert art_a.desc == cli_desc and art_a.circuit_root == cli_root
    ok_a, msg_a, _, _ = LV3.verify_llm_v3_dual(art_a, stmt_a, expected_circuit_root=cli_root)
    assert ok_a, f"Honest Model A failed: {msg_a}"
    assert len(art_a.container) == 8 * 1024 * 1024

    # Model B: Llama-like (`length` finish with hidden `cot_tokens` — `max_tokens - n_vis != n_cot`!)
    mc_b, _, _, stmt_b, wit_b = FW.build_synthetic_full_case(
        SMALL_ENV, seed=202, n_layers=3, d_model=32, n_q_heads=2, n_kv_heads=1,
        head_dim=16, d_ff=96, v_eff=64, eos_id=59, has_qk_norm=False, finish_reason=1, dfa_active=0,
    )
    assert len(wit_b.cot_tokens) > 0 and (stmt_b.max_tokens - len(stmt_b.vis_tokens)) != len(wit_b.cot_tokens)
    art_b = LV3.compile_and_prove_llm_v3(SMALL_ENV, stmt_b, wit_b, engine=eng, queries=128)
    ok_b, msg_b, _, _ = LV3.verify_llm_v3_dual(art_b, stmt_b, expected_circuit_root=cli_root)
    assert ok_b, f"Honest Model B failed: {msg_b}"
    assert art_a.circuit_root == art_b.circuit_root
    ba = {art_a.container[o:o + 64] for o in range(128, len(art_a.container), 64)} - {bytes(64)}
    bb = {art_b.container[o:o + 64] for o in range(128, len(art_b.container), 64)} - {bytes(64)}
    assert len(ba & bb) == 0

    # Turn 1 Multi-Turn (`has_prev_st = 1`): chain from Turn 0 (`St_prev` -> `St_new`),
    # proving Turn 1's `req_tokens` & `pub.bin` disclose ZERO tokens of Turn 0's hidden `cot_tokens`!
    rng_t1 = np.random.default_rng(909)
    mc_m0, tc_m0, dt_m0, stmt_m0, wit_m0 = FW.build_synthetic_full_case(
        SMALL_ENV, seed=555, n_layers=2, d_model=16, n_q_heads=2, n_kv_heads=1,
        head_dim=8, d_ff=80, v_eff=48, eos_id=41, has_qk_norm=True, finish_reason=0,
    )
    full_post_sys = list(stmt_m0.req_tokens)
    hist_m1 = full_post_sys[:8]   # e.g. `hist_m1[2:5]` was Turn 0's secret `<think>` CoT `H_0`!
    req_delta_m1 = full_post_sys[8:]
    secret_h0 = hist_m1[2:5]
    assert all(t not in req_delta_m1 and t not in stmt_m0.vis_tokens for t in secret_h0)
    st_prev_m1_fp4, prev_st_w_m1 = FTC.compute_st_new_fp4(
        (0, 0, 0, 0), mc_m0.model_id, tc_m0.trace_root, stmt_m0.dfa_root,
        req_horner_digest_fp2=(1, 2), vis_horner_digest_fp2=(3, 4),
        n_req=2, n_vis=2, finish_reason=0, max_tokens=16,
        temperature_scaled=0, top_p_scaled=1048576, dfa_active=1,
        hist_blocks=SMALL_ENV.hist_blocks, next_hist_tokens=hist_m1,
        next_hist_salt_fp4=rng_t1.integers(1, 1 << 60, size=(4,), dtype=np.uint64),
        return_words=True,
    )
    rd2_m1 = (
        int.from_bytes(FTC.hash_token_seq(req_delta_m1)[0:8], "little") % FMC.P,
        int.from_bytes(FTC.hash_token_seq(req_delta_m1)[8:16], "little") % FMC.P,
    )
    next_hist_m1 = hist_m1 + req_delta_m1 + list(wit_m0.cot_tokens) + list(stmt_m0.vis_tokens) + list(wit_m0.stop_tokens)
    st_new_m1_fp4, next_st_w_m1 = FTC.compute_st_new_fp4(
        st_prev_m1_fp4, mc_m0.model_id, tc_m0.trace_root, stmt_m0.dfa_root,
        req_horner_digest_fp2=rd2_m1, vis_horner_digest_fp2=stmt_m0.vis_digest_fp2(),
        n_req=len(req_delta_m1), n_vis=len(stmt_m0.vis_tokens),
        finish_reason=0, max_tokens=stmt_m0.max_tokens,
        temperature_scaled=stmt_m0.temperature_scaled,
        top_p_scaled=stmt_m0.top_p_scaled,
        dfa_active=stmt_m0.dfa_active,
        hist_blocks=SMALL_ENV.hist_blocks, next_hist_tokens=next_hist_m1,
        return_words=True,
    )
    stmt_turn1 = copy.deepcopy(stmt_m0)
    stmt_turn1.st_prev = FTC.FullInferenceStatement._root_bytes(st_prev_m1_fp4)
    stmt_turn1.st_new = FTC.FullInferenceStatement._root_bytes(st_new_m1_fp4)
    stmt_turn1.req_tokens = req_delta_m1
    wit_turn1 = FW.extract_welded_witness(
        SMALL_ENV, stmt_turn1, mc_m0, tc_m0, dt_m0,
        cot_tokens=wit_m0.cot_tokens, hist_tokens=hist_m1, stop_tokens=wit_m0.stop_tokens,
        prev_st_words=prev_st_w_m1, next_st_words=next_st_w_m1,
    )
    _, pseqs_t1 = VR2.decode_public_inputs(stmt_turn1.public_inputs_bytes())
    assert list(pseqs_t1[0]) == req_delta_m1
    assert all(t not in pseqs_t1[0] and t not in pseqs_t1[1] for t in secret_h0)
    art_turn1 = LV3.compile_and_prove_llm_v3(SMALL_ENV, stmt_turn1, wit_turn1, engine=eng, queries=128)
    ok_t1, msg_t1, _, _ = LV3.verify_llm_v3_dual(art_turn1, stmt_turn1, expected_circuit_root=cli_root)
    assert ok_t1, f"Honest Turn 1 failed: {msg_t1}"

    # Early `tool_use` (`finish_reason == 2`, private `stop_tokens = [tool_end_id]`, `0` `tool_end_id` in `pub.bin`)!
    _, _, _, stmt_t, wit_t = FW.build_synthetic_full_case(
        SMALL_ENV, seed=303, n_layers=2, d_model=16, n_q_heads=2, n_kv_heads=1,
        head_dim=8, d_ff=80, v_eff=48, eos_id=41, has_qk_norm=True, finish_reason=2,
    )
    assert wit_t.geom.tool_end_id not in stmt_t.vis_tokens
    assert int(wit_t.geom.tool_end_id).to_bytes(4, "little") not in stmt_t.public_inputs_bytes()
    art_tool = LV3.compile_and_prove_llm_v3(SMALL_ENV, stmt_t, wit_t, engine=eng, queries=128)
    ok_t, msg_t, _, _ = LV3.verify_llm_v3_dual(art_tool, stmt_t, expected_circuit_root=cli_root)
    assert ok_t, f"Early tool_use finish failed: {msg_t}"


def _forge_ffn_rec(w, stmt, what: str) -> None:
    """Witness-only forgery of the unified FFN sublayer on its FIRST in-circuit draw: shift the dense slot's gate
    observation (`g`) or the FFN output observation (`y`) welded into the residual."""
    from prover.fpn_prover.circuit import llm_v3_moe as MOE
    mc, tr = w.unified["mc"], w.unified["trace"]
    n_prompt = len(w.sys_tokens) + len(w.hist_tokens) + len(w.req_tokens)
    n_gen = len(w.cot_tokens) + len(w.vis_tokens) + len(w.stop_tokens)
    tb = {"prefill_cnt": n_prompt, "decode_start": n_prompt - 1, "decode_cnt": max(1, n_gen), "n_exec": tr.n_exec}
    x = MOE.derive_unified_ffn_draws(SMALL_ENV, mc, stmt.spot_seed_fp4(), tb)[0][0]
    rec = copy.deepcopy(tr.moe_rec[(x["t"], x["l"])])
    if what == "g":
        rec["slots"][8]["g"] = rec["slots"][8]["g"] + 50.0
    else:
        rec["y"] = rec["y"] + 50.0
    tr.moe_rec[(x["t"], x["l"])] = rec


def test_llm_v3_rejects_welded_chain_forgeries():
    pytest.importorskip("torch")
    eng = _cpu_eng()
    _, _, _, stmt, wit = FW.build_synthetic_full_case(
        SMALL_ENV, seed=404, n_layers=2, d_model=16, n_q_heads=2, n_kv_heads=1,
        head_dim=8, d_ff=80, v_eff=48, eos_id=41, has_qk_norm=True, finish_reason=0,
    )
    art_ok = LV3.compile_and_prove_llm_v3(SMALL_ENV, stmt, wit, engine=eng, queries=128)
    pin_root = art_ok.circuit_root

    for name, fn in (
        ("broken_emb_weld", lambda w: w.emb_st_open[0]["h_in"].__setitem__(0, int(w.emb_st_open[0]["h_in"][0]) + 500)),
        ("broken_attn_oproj_residual", lambda w: w.attn_yo_obs.__setitem__((0, 0), int(w.attn_yo_obs[0, 0]) + 50000)),
        ("broken_ffn_gate_swiglu", lambda w: _forge_ffn_rec(w, stmt, "g")),
        ("broken_ffn_down_residual", lambda w: _forge_ffn_rec(w, stmt, "y")),
        ("broken_kv_producer", lambda w: w.attn_k_post_hd.__setitem__((0, 0), int(w.attn_k_post_hd[0, 0]) + 500)),
        ("tampered_native_lse", lambda w: w.attn_qlse_open[0].__setitem__("lse_q8", int(w.attn_qlse_open[0]["lse_q8"]) + 512)),
        ("tampered_qraw_precommit", lambda w: w.attn_q_raw_hd.__setitem__((0, 0), int(w.attn_q_raw_hd[0, 0]) + 500)),
        ("disconnected_hL_to_lm_head", lambda w: w.gen_x_final.__setitem__((0, 0), int(w.gen_x_final[0, 0]) + 2000)),
        ("eos_inside_hidden_cot", lambda w: w.cot_tokens.__setitem__(0, w.geom.eos_id)),
        ("missing_think_end_in_cot", lambda w: w.cot_tokens.__setitem__(-1, 26)),
        ("eos_inside_visible_tokens", lambda w: w.vis_tokens.__setitem__(0, w.geom.eos_id)),
        ("tampered_hidden_sys_prompt", lambda w: w.sys_tokens.__setitem__(0, w.sys_tokens[0] + 1)),
    ):
        w_bad = copy.deepcopy(wit)
        fn(w_bad)
        old_f = Z.FORCE
        Z.FORCE = True
        try:
            art_bad = LV3.compile_and_prove_llm_v3(SMALL_ENV, stmt, w_bad, engine=eng, queries=128)
        finally:
            Z.FORCE = old_f
        ok, verdict, _, _ = LV3.verify_llm_v3_dual(art_bad, stmt, expected_circuit_root=pin_root)
        assert not ok, f"Forgery {name!r} escaped! verdict={verdict}"
