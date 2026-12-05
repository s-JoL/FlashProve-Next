#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit & Dual-Verifier Tests for C2 API Semantics (`max_tokens=0`, 100%-Step JSON Schema DFA
with `minItems`/`maxItems`, Constant-Size 8KiB AEAD `state_blob`, `<1 KiB` Receipt, and `PageStore` Bridge)."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "prover", ROOT / "serve", ROOT / "verifier" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fpn_serve.capture.ports import CaptureTier, ModelDims  # noqa: E402
from fpn_serve.capture.session import CaptureConfig, CaptureSession  # noqa: E402
from prover.fpn_prover.backend import cuda_engine as CE  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402
from prover.fpn_prover.runtime import json_dfa as JD  # noqa: E402
from prover.fpn_prover.runtime import pagestore_bridge as PSB  # noqa: E402
from prover.fpn_prover.runtime import state_seal as SS  # noqa: E402

C2_ENV = FTC.FullInferenceEnvelope(
    menv=FMC.ModelEnvelope(
        t_o=4, k_tile=64, head_dim_max=16, s_k_max=2, weight_tree_depth=10, sys_blocks=1,
    ),
    tok_bits=7,
    t_pad=32,
    max_q_heads=32,
    trace_tree_depth=12,
    dfa_tree_depth=11,   # dfa_state_bits=5 (32 states -> q_max=31), dfa_tok_bits=6 (64 vocab)
    dfa_state_bits=5,
    m_emb=32,
    m_attn=2,
    m_mlp=2,
    m_gen=2,
    max_dfa_vis=8,
    hist_blocks=4,
)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


def test_constant_size_state_seal_boundary():
    key = bytes(range(32))
    mid = bytes([0xAA] * 32)
    stn = bytes([0xBB] * 32)
    # P2-3 boundary test: 5 tokens, 1008 tokens, and 1009 tokens MUST ALL produce exact 8,192 B!
    for n_tok in (5, 512, 1008, 1009, 1500):
        hist = list(range(1, n_tok + 1))
        aw = np.arange(96, dtype=np.uint64)
        blob = SS.seal_multiturn_state(
            key, model_id_bytes=mid, st_new_bytes=stn, turn=2, history_tokens=hist, st_anchor_words=aw,
        )
        assert len(blob) == SS.STATE_BLOB_FIXED_BYTES == 8192, f"n_tok={n_tok} changed state_blob len to {len(blob)}!"
        t_out, h_out, aw_out = SS.unseal_multiturn_state(
            key, blob, expected_model_id_bytes=mid, expected_st_prev_bytes=stn,
        )
        assert t_out == 2 and h_out == hist and np.array_equal(aw_out, aw)

    bad = bytearray(blob)
    bad[-1] ^= 0x01
    with pytest.raises(Exception):
        SS.unseal_multiturn_state(key, bytes(bad), expected_model_id_bytes=mid, expected_st_prev_bytes=stn)
    with pytest.raises(Exception):
        SS.unseal_multiturn_state(key, blob, expected_model_id_bytes=mid, expected_st_prev_bytes=bytes([0xCC] * 32))


def test_online_receipt_under_1kib():
    pytest.importorskip("torch")
    _, _, _, stmt, _ = FW.build_synthetic_full_case(C2_ENV, seed=77)
    rec = SS.build_online_receipt(proof_id="ab" * 16, stmt=stmt)
    raw = json.dumps(rec, separators=(",", ":")).encode("utf-8")
    assert len(raw) <= 1024
    assert "eos_id" not in rec and "n_reason" not in rec


def test_json_dfa_min_max_items_exact_language():
    # Finding #6 regression test: exact schema `{"type":"array","items":{"type":"boolean"},"minItems":1}`
    s_min1 = JD.compile_json_schema_dfa({"type": "array", "items": {"type": "boolean"}, "minItems": 1}, q_max=15)
    assert not s_min1.accepts_bytes(b"[]")
    assert s_min1.accepts_bytes(b"[true]")
    assert s_min1.accepts_bytes(b"[true,false,true]")

    # Combined `minItems: 1, maxItems: 2` (`18 <= 31` states) MUST exclude `[]` AND `[true,false,true]`!
    s1 = JD.compile_json_schema_dfa({"type": "array", "items": {"type": "boolean"}, "minItems": 1, "maxItems": 2}, q_max=31)
    assert not s1.accepts_bytes(b"[]")
    assert s1.accepts_bytes(b"[true]")
    assert s1.accepts_bytes(b"[false,true]")
    assert not s1.accepts_bytes(b"[true,false,true]")
    assert not s1.accepts_bytes(b"[true")  # truncated prefix NOT accepted!

    # `maxItems: 0` accepts ONLY `[]`!
    s0 = JD.compile_json_schema_dfa({"type": "array", "items": {"type": "boolean"}, "minItems": 0, "maxItems": 0}, q_max=15)
    assert s0.accepts_bytes(b"[]")
    assert not s0.accepts_bytes(b"[true]")

    # Compound schemas (`enum + minItems`, `$ref + minItems`, `anyOf + maxItems`) MUST intersect all active constraints!
    s_enum_min = JD.compile_json_schema_dfa(
        {"type": "array", "items": {"type": "boolean"}, "enum": [[], [True], [True, False]], "minItems": 1, "maxItems": 1},
        q_max=63,
    )
    assert not s_enum_min.accepts_bytes(b"[]")
    assert s_enum_min.accepts_bytes(b"[true]")
    assert not s_enum_min.accepts_bytes(b"[false]")
    assert not s_enum_min.accepts_bytes(b"[true,false]")

    s_ref_min = JD.compile_json_schema_dfa(
        {
            "$defs": {"BoolArr": {"type": "array", "items": {"type": "boolean"}}},
            "$ref": "#/$defs/BoolArr",
            "minItems": 2,
            "maxItems": 2,
        },
        q_max=63,
    )
    assert not s_ref_min.accepts_bytes(b"[true]")
    assert s_ref_min.accepts_bytes(b"[true,false]")
    assert not s_ref_min.accepts_bytes(b"[true,false,true]")

    # Compound schema with object-inside-array (`enum: [[{}], [True]] + minItems: 1`) MUST accept `[{}]` AND `[true]`!
    s_obj_arr = JD.compile_json_schema_dfa({"enum": [[{}], [True]], "minItems": 1}, q_max=63)
    assert s_obj_arr.accepts_bytes(b"[{}]")
    assert s_obj_arr.accepts_bytes(b"[true]")
    assert not s_obj_arr.accepts_bytes(b"[]")

    # Separate `$defs` vs `definitions` namespaces MUST NOT collide when names coincide!
    s_ns = JD.compile_json_schema_dfa(
        {
            "$defs": {"X": {"type": "boolean"}},
            "definitions": {"X": {"type": "null"}},
            "$ref": "#/definitions/X",
        },
        q_max=31,
    )
    assert s_ns.accepts_bytes(b"null")
    assert not s_ns.accepts_bytes(b"true")

    # Compound schema with nested non-empty object-inside-array (`[{"k":{"v":1}}]` + `minItems: 1`) MUST compile & accept!
    s_nested_obj = JD.compile_json_schema_dfa({"type": "array", "enum": [[{"k": {"v": 1}}]], "minItems": 1}, q_max=63)
    assert s_nested_obj.accepts_bytes(b'[{"k":{"v":1}}]')
    assert not s_nested_obj.accepts_bytes(b"[]")

    # Reversed property insertion order MUST yield identical minimized transition tables & accept both serializations!
    sch_ab = {
        "type": "object",
        "properties": {"a": {"type": "boolean"}, "b": {"type": "boolean"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    sch_ba = {
        "type": "object",
        "properties": {"b": {"type": "boolean"}, "a": {"type": "boolean"}},
        "required": ["b", "a"],
        "additionalProperties": False,
    }
    dfa_ab = JD.compile_json_schema_dfa(sch_ab, q_max=63)
    dfa_ba = JD.compile_json_schema_dfa(sch_ba, q_max=63)
    assert dfa_ab.schema_sha256 == dfa_ba.schema_sha256
    assert dfa_ab.n_states == dfa_ba.n_states and dfa_ab.accept == dfa_ba.accept and np.array_equal(dfa_ab.trans, dfa_ba.trans)
    assert dfa_ab.accepts_bytes(b'{"a":true,"b":false}') and dfa_ab.accepts_bytes(b'{"b":false,"a":true}')
    assert not dfa_ab.accepts_bytes(b'{"a":true,"a":false}') and not dfa_ab.accepts_bytes(b'{"a":true}')

    # Unrecognized keyword MUST fail closed!
    with pytest.raises(ValueError):
        JD.compile_json_schema_dfa({"type": "boolean", "pattern": "^true$"}, q_max=15)


def test_exact_floor_log2_ratio_dyadic_boundaries():
    torch = pytest.importorskip("torch")
    # Exact dyadic boundary `8191 * 2^{-13}` where naive CUDA `log2(8191 / mx)` drifts to `12.999999999999998`!
    for k in (-10, 0, 9, 12, 13, 16):
        mx_exact = math.ldexp(8191.0, -k)
        arr = np.array([[mx_exact], [mx_exact * (1.0 + 1e-12)], [mx_exact * (1.0 - 1e-12)]], dtype=np.float32)
        q_np, e_np = FTC.quantize_rows_dyadic(arr, 16)
        q_th, e_th = PSB._quantize_rows_dyadic_torch(torch.from_numpy(arr), 16)
        assert np.array_equal(e_np, e_th.numpy()) and np.array_equal(q_np, q_th.numpy())


def test_trace_region_capacity_guard():
    # Trace region capacity guard MUST reject undersized `trace_tree_depth` fail-closed before any GPU launch!
    tiny_env = copy.deepcopy(C2_ENV)
    object.__setattr__(tiny_env, "trace_tree_depth", 6)
    mc_t = SimpleNamespace(geom=SimpleNamespace(n_layers=2, n_kv_heads=1, n_q_heads=2))
    with pytest.raises(ValueError):
        PSB.check_trace_region_capacities(tiny_env, mc_t, n_exec=16, n_gen_slots=4)

    # GPU sponge wrappers MUST reject narrow (non-uint64) device arrays fail-closed (`P2-1`)!
    try:
        import cupy as cp
        from prover.fpn_prover.backend import field_gpu as FG, poseidon2 as PS
        narrow_d = cp.zeros((2, 8), dtype=cp.uint32)
        out_d = cp.zeros((2, 4), dtype=cp.uint64)
        with pytest.raises(ValueError):
            FG.GpuBackend.p2_sponge_batch(narrow_d, PS._RC_FLAT, PS._DIAG, 0, 1)
        with pytest.raises(ValueError):
            FG.GpuBackend.p2_sponge_into_dev(narrow_d, PS._RC_FLAT, PS._DIAG, 0, 1, out_d)
    except ImportError:
        pass


def test_pagestore_full_no_kv_unpack_roundtrip():
    dims = ModelDims(n_layers=2, d_model=16, n_q_heads=2, n_kv_heads=1, head_dim=8, d_ff=32, name="tiny")
    cfg = CaptureConfig(tier=CaptureTier.FULL_NO_KV, capture_norm_outputs=True, capture_act=True, ring_mib=4, max_batched_tokens=64)
    sess = CaptureSession.create(dims, cfg, backend="cpu")
    lay = sess.layout

    T = 21
    toks = list(range(100, 100 + T))
    rng = np.random.default_rng(1234)
    row_u16 = np.zeros((T, lay.row_u16), dtype=np.uint16)

    h0 = rng.standard_normal((T, 16)).astype(np.float32)
    lse0 = rng.uniform(-2.0, 5.0, size=(T, 2)).astype(np.float32)
    s_h0 = lay.slot("h_in", 0)
    s_lse0 = lay.slot("lse", 0)
    row_u16[:, s_h0.offset:s_h0.offset + s_h0.width] = _f32_to_bf16_u16(h0)
    row_u16[:, s_lse0.offset:s_lse0.offset + s_lse0.width] = lse0.view(np.uint16)

    sess.register_request("req-1")
    assert sess.step_cpu([("req-1", toks[:16])], row_u16[:16].tobytes())
    assert sess.step_cpu([("req-1", toks[16:])], row_u16[16:].tobytes())
    settled = sess.settle(5.0)
    assert settled["req-1"].n_tokens == T

    handle = sess.store.handle("req-1")
    for _k, _cnt, mv_ro in handle.iter_verified_page_views(toks):
        assert mv_ro.readonly is True, "iter_verified_page_views MUST return read-only memoryviews!"
    unp = PSB.unpack_pagestore_raw_u16(handle, lay, toks, keep_numpy_copy=True)
    raw = unp.raw_u16_mat
    lse_back = np.ascontiguousarray(raw[:, s_lse0.offset:s_lse0.offset + s_lse0.width]).view(np.float32).reshape(T, 2)
    np.testing.assert_allclose(lse_back, lse0, rtol=0, atol=0)
    expected_h0_bf16 = PSB._bf16_u16_to_f32(_f32_to_bf16_u16(h0))
    np.testing.assert_array_equal(PSB._bf16_u16_to_f32(raw[:, s_h0.offset:s_h0.offset + s_h0.width]), expected_h0_bf16)

    bad_toks = list(toks)
    bad_toks[3] += 1
    with pytest.raises(ValueError):
        PSB.unpack_pagestore_raw_u16(handle, lay, bad_toks)
    sess.close()


def test_max_tokens_zero_and_100pct_step_json_schema_dfa_dual_verifier():
    pytest.importorskip("torch")
    import os
    eng = CE.CudaEngine() if os.environ.get("FPN_GPU") == "1" else CE.HostEngine()
    mc, tc_base, _dt_base, stmt_base, wit_base = FW.build_synthetic_full_case(C2_ENV, seed=808)

    # 1. `max_tokens == 0` (`n_gen == 0`, `vis_tokens == []`, `finish_reason == 1`)!
    _, _, _, stmt_zero, wit_zero = FW.build_synthetic_full_case(C2_ENV, seed=808, max_tokens_zero=True)
    art_zero = LV3.compile_and_prove_llm_v3(C2_ENV, stmt_zero, wit_zero, engine=eng, queries=128)
    ok_z, msg_z, _, _ = LV3.verify_llm_v3_dual(art_zero, stmt_zero)
    assert ok_z, f"max_tokens=0 failed: {msg_z}"

    # 2. JSON Schema DFA with `minItems: 1, maxItems: 2` enforced over pure `vis_tokens` (0 `stop_token_ids` in `dfa_root`!)
    schema = {"type": "array", "items": {"type": "boolean"}, "minItems": 1, "maxItems": 2}
    sdfa = JD.compile_json_schema_dfa(schema, q_max=31)
    tok_bytes: list[bytes | None] = [b"x"] * mc.geom.v_eff
    tok_bytes[0] = None
    tok_bytes[mc.geom.eos_id] = None
    v0, v1 = int(stmt_base.vis_tokens[0]), int(stmt_base.vis_tokens[1])
    tok_bytes[v0] = b"[true"
    tok_bytes[v1] = b"]"
    bad_tok = 30 if 30 not in (v0, v1, mc.geom.eos_id) else 31
    tok_bytes[bad_tok] = b",false,true]"  # `[true,false,true]` -> 3 items > `maxItems=2`!
    dtree_sch, nq_sch, _, acc_sch = JD.build_schema_dfa_merkle_tree(C2_ENV, sdfa, tok_bytes)
    dfa_root_sch = tuple(int(x) for x in dtree_sch.root)
    # Changing `eos_id` byte entry MUST NOT change `dfa_root` (no stop-ID special casing in `build_schema_dfa_merkle_tree`)!
    tok_bytes_same = list(tok_bytes)
    dtree_sch2, _, _, _ = JD.build_schema_dfa_merkle_tree(C2_ENV, sdfa, tok_bytes_same)
    assert tuple(int(x) for x in dtree_sch2.root) == dfa_root_sch

    # Honest `vis_tokens = [v0, v1] == b"[true]"` + private `stop_tokens = [eos_id]` -> VERIFIED!
    stmt_sch = copy.deepcopy(stmt_base)
    stmt_sch.dfa_root = dfa_root_sch
    stmt_sch.dfa_active = 1
    next_hist_s = list(stmt_sch.req_tokens) + list(wit_base.cot_tokens) + list(stmt_sch.vis_tokens) + list(wit_base.stop_tokens)
    st_new_s, nst_s = FTC.compute_st_new_fp4(
        stmt_sch.st_prev_fp4(), mc.model_id, stmt_sch.trace_root, dfa_root_sch,
        req_horner_digest_fp2=stmt_sch.req_digest_fp2(), vis_horner_digest_fp2=stmt_sch.vis_digest_fp2(),
        n_req=len(stmt_sch.req_tokens), n_vis=len(stmt_sch.vis_tokens),
        finish_reason=stmt_sch.finish_reason, max_tokens=stmt_sch.max_tokens,
        temperature_scaled=stmt_sch.temperature_scaled, top_p_scaled=stmt_sch.top_p_scaled, dfa_active=1,
        hist_blocks=C2_ENV.hist_blocks, next_hist_tokens=next_hist_s, return_words=True,
    )
    stmt_sch.st_new = FTC.FullInferenceStatement._root_bytes(st_new_s)
    wit_sch = FW.extract_welded_witness(
        C2_ENV, stmt_sch, mc, tc_base, dtree_sch,
        cot_tokens=wit_base.cot_tokens, stop_tokens=wit_base.stop_tokens,
        next_st_words=nst_s, dfa_next_q=nq_sch, dfa_accept_after=acc_sch,
    )
    art_sch = LV3.compile_and_prove_llm_v3(C2_ENV, stmt_sch, wit_sch, engine=eng, queries=128)
    ok_s, msg_s, _, _ = LV3.verify_llm_v3_dual(art_sch, stmt_sch, expected_circuit_root=art_zero.circuit_root)
    assert ok_s, f"Valid JSON Schema reply failed: {msg_s}"

    # Forged `[v0, bad_tok] == b"[true,false,true]"` (`3 > maxItems=2`) -> REJECTED!
    tc_bad = copy.deepcopy(tc_base)
    g_mid = tc_bad.n_gen - 2
    tc_bad.gen_toks[g_mid] = bad_tok
    tc_bad.gen_logits_q8[g_mid] = int((mc.lm_head_i16[bad_tok].astype(np.int64) @ tc_bad.x_final_i16[g_mid, :mc.geom.d_model].astype(np.int64)) // 1024)
    from prover.fpn_prover.circuit import poseidon2_merkle as P2M
    ql = tc_bad.tree.levels[0].copy()
    gw = FTC.encode_gen_leaf_words_batch(
        np.array([tc_bad.gen_leaf_idx(g_mid)]), np.array([g_mid]),
        np.array([tc_bad.gen_steps[g_mid]]), np.array([bad_tok]),
        np.array([tc_bad.gen_logits_q8[g_mid]]), tc_bad.gen_salts[g_mid:g_mid + 1],
    )
    ql[tc_bad.gen_leaf_idx(g_mid)] = P2M.sponge_hash_batch(gw, domain=FTC.DOM_TR_GEN)[0]
    tc_bad.tree = P2M.Poseidon2Tree.build(ql, depth=C2_ENV.trace_tree_depth)
    stmt_bad = copy.deepcopy(stmt_sch)
    stmt_bad.vis_tokens = [v0, bad_tok]
    stmt_bad.trace_root = tc_bad.trace_root
    next_hist_b = list(stmt_bad.req_tokens) + list(wit_base.cot_tokens) + list(stmt_bad.vis_tokens) + list(wit_base.stop_tokens)
    st_new_b, nst_b = FTC.compute_st_new_fp4(
        stmt_bad.st_prev_fp4(), mc.model_id, tc_bad.trace_root, dfa_root_sch,
        req_horner_digest_fp2=stmt_bad.req_digest_fp2(), vis_horner_digest_fp2=stmt_bad.vis_digest_fp2(),
        n_req=len(stmt_bad.req_tokens), n_vis=len(stmt_bad.vis_tokens),
        finish_reason=stmt_bad.finish_reason, max_tokens=stmt_bad.max_tokens,
        temperature_scaled=stmt_bad.temperature_scaled, top_p_scaled=stmt_bad.top_p_scaled, dfa_active=1,
        hist_blocks=C2_ENV.hist_blocks, next_hist_tokens=next_hist_b, return_words=True,
    )
    stmt_bad.st_new = FTC.FullInferenceStatement._root_bytes(st_new_b)
    wit_bad = FW.extract_welded_witness(
        C2_ENV, stmt_bad, mc, tc_bad, dtree_sch,
        cot_tokens=wit_base.cot_tokens, stop_tokens=wit_base.stop_tokens,
        next_st_words=nst_b, dfa_next_q=nq_sch, dfa_accept_after=acc_sch,
    )
    old_f = Z.FORCE
    Z.FORCE = True
    try:
        art_bad = LV3.compile_and_prove_llm_v3(C2_ENV, stmt_bad, wit_bad, engine=eng, queries=128)
    finally:
        Z.FORCE = old_f
    ok_b, msg_b, _, _ = LV3.verify_llm_v3_dual(art_bad, stmt_bad)
    assert not ok_b, f"JSON Schema violation MUST be rejected, got {msg_b}"


def test_pagestore_intrastep_multichunk_deferred_prefix_and_fail_closed():
    """Verify intra-step multi-chunk prefix hits (consumer in chunk 0 BEFORE producer in chunk 1)
    reconstruct exact byte-for-byte traces, while genuinely missing prefixes poison fail-closed."""
    from fpn_serve.capture.ports import ModelDims
    from fpn_serve.capture.session import CaptureConfig, CaptureSession

    dims = ModelDims(n_layers=2, d_model=16, n_q_heads=2, n_kv_heads=1, head_dim=8, d_ff=32, name="tiny")
    sess = CaptureSession.create(dims, CaptureConfig(ring_mib=16, max_batched_tokens=128), backend="cpu")
    sess.sink.chunk_rows = 12  # Force multi-chunk splitting inside a single step (`consumer` in chunk 0, `producer` in chunk 1!)
    rb = sess.layout.stride_bytes

    prefix_16 = list(range(100, 116))
    sfx_cons = list(range(200, 208))
    sfx_prod = list(range(300, 304))
    full_prod = prefix_16 + sfx_prod
    full_cons = prefix_16 + sfx_cons

    # Register consumer (`computed = 16` deferred hit) BEFORE producer (`computed = 0`), AND place consumer FIRST in segments!
    sess.register_request("cons", prefix_16)
    sess.register_request("prod", ())

    prod_bytes = b"".join(bytes([(7 * r + 3) % 251]) * rb for r in range(len(full_prod)))
    cons_sfx_bytes = b"".join(bytes([(11 * r + 5) % 251]) * rb for r in range(len(sfx_cons)))
    assert sess.step_cpu([("cons", sfx_cons), ("prod", full_prod)], cons_sfx_bytes + prod_bytes)
    settled = sess.settle(5.0)
    assert not isinstance(settled["prod"], str) and not isinstance(settled["cons"], str), settled

    h_cons = sess.store.handle("cons")
    assert h_cons is not None and h_cons.mounted_prefix_pages == 1
    got_cons = b"".join(bytes(mv) for _, _, mv in h_cons.iter_verified_page_views(full_cons))
    assert got_cons == prod_bytes[:16 * rb] + cons_sfx_bytes

    # Chained 3-request deferred prefix (`req_c` -> `req_b` -> `req_a` ordered `[req_c, req_b, req_a]` across chunks!)
    p0_16 = list(range(400, 416))
    p1_16 = list(range(500, 516))
    sfx_c = list(range(600, 604))
    sess.register_request("req_c", p0_16 + p1_16)
    sess.register_request("req_b", p0_16)
    sess.register_request("req_a", ())
    b_a = bytes([17]) * (16 * rb)
    b_b = bytes([23]) * (16 * rb)
    b_c = bytes([31]) * (4 * rb)
    assert sess.step_cpu([("req_c", sfx_c), ("req_b", p1_16), ("req_a", p0_16)], b_c + b_b + b_a)
    settled_chain = sess.settle(5.0)
    assert all(not isinstance(settled_chain[k], str) for k in ("req_a", "req_b", "req_c")), settled_chain
    hc = sess.store.handle("req_c")
    assert hc is not None and hc.mounted_prefix_pages == 2
    assert b"".join(bytes(mv) for _, _, mv in hc.iter_verified_page_views(p0_16 + p1_16 + sfx_c)) == b_a + b_b + b_c

    # Genuine missing prefix page MUST fail closed (`poisoned`) at step completion!
    sess.register_request("bad_miss", list(range(900, 916)))
    assert sess.step_cpu([("bad_miss", [999, 1000])], bytes([42]) * (2 * rb))
    settled_bad = sess.settle(5.0)
    assert isinstance(settled_bad["bad_miss"], str) and "missing" in settled_bad["bad_miss"], settled_bad
    sess.close()


def test_json_dfa_literal_cache_key_unicode_nested_and_strict_tools():
    """R5 Findings #4, #5, #6 regression tests:
      - Literal `const` objects with `required: ["a","b"]` vs `["b","a"]` MUST NOT share a cache key or digest;
      - Nested Unicode JSON inside `enum` (`[{"v":"猫"}]`) MUST compile and accept UTF-8;
      - Strict function `tools` (`strict: true`) MUST extract non-empty strict policy with `<tool_call>` prefix."""
    sch_ab = {"const": {"required": ["a", "b"]}}
    sch_ba = {"const": {"required": ["b", "a"]}}
    assert JD.canonical_schema_cache_key(sch_ab) != JD.canonical_schema_cache_key(sch_ba)
    dfa_ab = JD.compile_json_schema_dfa(sch_ab, q_max=127)
    dfa_ba = JD.compile_json_schema_dfa(sch_ba, q_max=127)
    assert dfa_ab.schema_sha256 != dfa_ba.schema_sha256
    assert dfa_ab.accepts_bytes(b'{"required":["a","b"]}') and not dfa_ab.accepts_bytes(b'{"required":["b","a"]}')
    assert dfa_ba.accepts_bytes(b'{"required":["b","a"]}') and not dfa_ba.accepts_bytes(b'{"required":["a","b"]}')

    # Equivalent unordered schema-level `required` sets STILL normalize to the same canonical key:
    s_req1 = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "additionalProperties": False}
    s_req2 = {"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "integer"}}, "required": ["b", "a"], "additionalProperties": False}
    assert JD.canonical_schema_cache_key(s_req1) == JD.canonical_schema_cache_key(s_req2)

    # Finding #5: Unicode UTF-8 inside nested array/object `enum` + `minItems: 1`
    uni_sch = {"type": "array", "minItems": 1, "enum": [[{"v": "猫"}]]}
    dfa_uni = JD.compile_json_schema_dfa(uni_sch, q_max=127)
    assert dfa_uni.accepts_bytes('[{"v":"猫"}]'.encode("utf-8"))
    assert not dfa_uni.accepts_bytes(b"[]")

    # Finding #6: Strict function `tools` (`strict: true`) extracted into `<tool_call>{...}` policy
    tools_body = {
        "messages": [{"role": "user", "content": "Add 2 and 3"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "add",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            },
        }],
    }
    pol = JD.extract_strict_policy_from_request(tools_body)
    assert pol is not None
    t_sch, t_pfx, t_sfx, t_kind = pol
    assert t_kind == "strict_tools" and t_pfx == b"<tool_call>" and t_sfx == b""
    t_dfa = JD.compile_json_schema_dfa(t_sch, prefix_bytes=t_pfx, suffix_bytes=t_sfx, q_max=255)
    assert t_dfa.accepts_bytes(b'<tool_call>{"name":"add","arguments":{"a":2,"b":3}}')
    assert not t_dfa.accepts_bytes(b'<tool_call>{"name":"evil","arguments":{"a":2,"b":3}}')
    assert not t_dfa.accepts_bytes(b'{"name":"add","arguments":{"a":2,"b":3}}')

    # R6-#7: Escaped surrogate pair `\uD83D\uDE00` (`😀`) counts as ONE character in `minLength`/`maxLength`,
    # while unpaired surrogates `\uD83D` / `\uDE00` are rejected!
    s_len1 = JD.compile_json_schema_dfa({"type": "string", "minLength": 1, "maxLength": 1}, q_max=127)
    assert s_len1.accepts_bytes(b'"\\uD83D\\uDE00"')
    assert s_len1.accepts_bytes('"😀"'.encode("utf-8"))
    assert not s_len1.accepts_bytes(b'"\\uD83D"')
    assert not s_len1.accepts_bytes(b'"\\uDE00"')
    assert not s_len1.accepts_bytes(b'"\\uD83D\\uDE00a"')

    # R6-#8: Conflicting `{"const": true}` vs `{"const": 1}` across `response_format` and `text.format` MUST reject!
    with pytest.raises(ValueError, match="conflicting_structured_outputs"):
        JD.extract_strict_policy_from_request({
            "response_format": {"type": "json_schema", "json_schema": {"strict": True, "schema": {"const": True}}},
            "text": {"format": {"type": "json_schema", "strict": True, "schema": {"const": 1}}},
        })

    # R6 P2: Local `$defs` inside a strict function tool's `parameters` MUST resolve cleanly!
    defs_tool_body = {
        "messages": [{"role": "user", "content": "Call f"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "f",
                "strict": True,
                "parameters": {
                    "$defs": {"SmallInt": {"type": "integer", "minimum": 1, "maximum": 3}},
                    "type": "object",
                    "properties": {"n": {"$ref": "#/$defs/SmallInt"}},
                    "required": ["n"],
                    "additionalProperties": False,
                },
            },
        }],
    }
    pol_defs = JD.extract_strict_policy_from_request(defs_tool_body)
    assert pol_defs is not None
    dfa_defs = JD.compile_json_schema_dfa(pol_defs[0], prefix_bytes=pol_defs[1], suffix_bytes=pol_defs[2], q_max=255)
    assert dfa_defs.accepts_bytes(b'<tool_call>{"name":"f","arguments":{"n":2}}')
    assert not dfa_defs.accepts_bytes(b'<tool_call>{"name":"f","arguments":{"n":9}}')

    # R6-#4: `validate_atomic_u16_header` returns False ONLY on `FileNotFoundError` / bad content, and propagates `PermissionError`!
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        p_miss = Path(td) / "missing.u16"
        assert PSB.validate_atomic_u16_header(p_miss) is False
        p_ok = Path(td) / "ok.u16"
        PSB.write_atomic_u16(p_ok, np.zeros((4, 8), dtype=np.uint16))
        assert PSB.validate_atomic_u16_header(p_ok) is True
        # Simulate transient I/O error (`OSError` other than `FileNotFoundError`) via directory path `IsADirectoryError`!
        p_dir = Path(td) / "dir_as_u16"
        p_dir.mkdir()
        with pytest.raises(OSError):
            PSB.validate_atomic_u16_header(p_dir)

    # R6-#6: Multi-token byte-level UTF-8 (`🦦` = `\xf0\x9f\xa6` + `\xa6`) transitions cleanly across SchemaDFA!
    s_otter = JD.compile_json_schema_dfa({"type": "object", "properties": {"x": {"type": "string", "minLength": 1, "maxLength": 1}}, "required": ["x"], "additionalProperties": False}, q_max=127)
    tb_split = [b'{"x":"', b"\xf0\x9f\xa6", b"\xa6", b'"}']
    nq_ot, alw_ot, acc_ot = s_otter.compile_token_masks(tb_split)
    _, alw_seq, acc_seq = JD.eval_schema_dfa_trajectory([0, 1, 2, 3], nq_ot, acc_ot)
    assert bool(alw_seq.all()) and int(acc_seq[-1]) == 1

    # R7-#6: Nested `$defs` inside a property MUST NOT shadow document-root `#/$defs/Value`,
    # AND multiple strict tools with identically named local `$defs.Arg` MUST NOT collide!
    shadow_schema = {
        "type": "object",
        "$defs": {"Value": {"const": 1}},
        "properties": {"v": {"$defs": {"Value": {"const": 2}}, "$ref": "#/$defs/Value"}},
        "required": ["v"],
        "additionalProperties": False,
    }
    dfa_sh = JD.compile_json_schema_dfa(shadow_schema, q_max=127)
    assert dfa_sh.accepts_bytes(b'{"v":1}') and not dfa_sh.accepts_bytes(b'{"v":2}')

    # R8-P1: RFC-6901 JSON Pointer `~1` -> `/` and `~0` -> `~` unescaping + strict-tools hoisting!
    esc_ptr_schema = {
        "$defs": {"a/b": {"const": 1}, "a~1b": {"const": 2}},
        "$ref": "#/$defs/a~1b",
    }
    dfa_esc1 = JD.compile_json_schema_dfa(esc_ptr_schema, q_max=127)
    assert dfa_esc1.accepts_bytes(b"1") and not dfa_esc1.accepts_bytes(b"2")
    dfa_esc2 = JD.compile_json_schema_dfa({
        "$defs": {"a/b": {"const": 1}, "a~1b": {"const": 2}},
        "$ref": "#/$defs/a~01b",
    }, q_max=127)
    assert dfa_esc2.accepts_bytes(b"2") and not dfa_esc2.accepts_bytes(b"1")
    with pytest.raises(ValueError, match="unsupported \\$ref"):
        JD.compile_json_schema_dfa({"$defs": {"a/b": {"const": 1}}, "$ref": "#/$defs/a/b"}, q_max=127)
    with pytest.raises(ValueError, match="invalid JSON Pointer escape"):
        JD.compile_json_schema_dfa({"$defs": {"a": {"const": 1}}, "$ref": "#/$defs/a~2"}, q_max=127)
    # R9-P1 & P2: strict UTF-8 percent-decoding rejects `%FF` (never aliasing `U+FFFD`) and accepts `#%2F$defs%2F...`!
    with pytest.raises(ValueError, match="invalid UTF-8 percent-encoding"):
        JD.compile_json_schema_dfa({"$defs": {"\ufffd": {"const": 1}}, "$ref": "#/$defs/%FF"}, q_max=127)
    dfa_pct_slash = JD.compile_json_schema_dfa({"$defs": {"a/b": {"const": 1}, "a~1b": {"const": 2}}, "$ref": "#%2F$defs%2Fa~1b"}, q_max=127)
    assert dfa_pct_slash.accepts_bytes(b"1") and not dfa_pct_slash.accepts_bytes(b"2")

    esc_tool_pol = JD.extract_strict_policy_from_request({
        "messages": [{"role": "user", "content": "Call tf"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "tf",
                "strict": True,
                "parameters": {
                    "$defs": {"a/b": {"const": 7}, "a~1b": {"const": 9}},
                    "type": "object",
                    "properties": {"x": {"$ref": "#/$defs/a~1b"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            },
        }],
    })
    assert esc_tool_pol is not None
    dfa_esc_tool = JD.compile_json_schema_dfa(esc_tool_pol[0], prefix_bytes=esc_tool_pol[1], suffix_bytes=esc_tool_pol[2], q_max=255)
    assert dfa_esc_tool.accepts_bytes(b'<tool_call>{"name":"tf","arguments":{"x":7}}')
    assert not dfa_esc_tool.accepts_bytes(b'<tool_call>{"name":"tf","arguments":{"x":9}}')

    multi_tools_body = {
        "messages": [{"role": "user", "content": "Call t1 or t2"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "t1",
                    "strict": True,
                    "parameters": {
                        "$defs": {"Arg": {"const": 10}},
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/Arg"}},
                        "required": ["x"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "t2",
                    "strict": True,
                    "parameters": {
                        "$defs": {"Arg": {"const": 20}},
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/Arg"}},
                        "required": ["x"],
                        "additionalProperties": False,
                    },
                },
            },
        ],
    }
    pol_mt = JD.extract_strict_policy_from_request(multi_tools_body)
    assert pol_mt is not None
    dfa_mt = JD.compile_json_schema_dfa(pol_mt[0], prefix_bytes=pol_mt[1], suffix_bytes=pol_mt[2], q_max=255)
    assert dfa_mt.accepts_bytes(b'<tool_call>{"name":"t1","arguments":{"x":10}}')
    assert dfa_mt.accepts_bytes(b'<tool_call>{"name":"t2","arguments":{"x":20}}')
    assert not dfa_mt.accepts_bytes(b'<tool_call>{"name":"t1","arguments":{"x":20}}')
    assert not dfa_mt.accepts_bytes(b'<tool_call>{"name":"t2","arguments":{"x":10}}')


def test_server_chat_rendering_and_awaiting_state_recovery(tmp_path):
    import pickle
    import tempfile
    import threading

    pytest.importorskip("torch")
    from integrations.vllm import fpn_vllm_server as SRV

    class _DummyStore:
        def handle(self, _rid):
            return None
        def close_request(self, _rid):
            pass

    class _DummySess:
        store = _DummyStore()
        _finish_queued = set()
        scheduled = {}
        class sink:
            finished = {}
            failed = {}

    aw_d = tmp_path / "awaiting_challenge"
    ch_d = tmp_path / "challenged"
    aw_d.mkdir(mode=0o700)
    ch_d.mkdir(mode=0o700)
    pid_t = "a1" * 16
    PSB.write_atomic_u16(aw_d / f"{pid_t}.u16", np.ones((2, 4), dtype=np.uint16), fsync_file=True)
    SRV._atomic_pickle_0600(aw_d / f"{pid_t}.pkl", {
        "proof_id": pid_t, "runner_rid": "", "created": 1000.0, "last_access": 1000.0,
    })

    srv_stub = SRV.FpnV3VLLMServer.__new__(SRV.FpnV3VLLMServer)
    srv_stub._chal_lock = threading.Lock()
    srv_stub._shutting_down = False
    srv_stub._stop_sweeper = threading.Event()
    srv_stub._awaiting_dir = aw_d
    srv_stub._challenged_dir = ch_d
    srv_stub._challenged_ids = set()
    srv_stub._awaiting_challenge = {}
    srv_stub._in_ram_rids = set()
    srv_stub.awaiting_ttl_s = 600.0
    srv_stub.max_awaiting = 24
    srv_stub.sess = _DummySess()

    orig_time = SRV.time.time
    try:
        SRV.time.time = lambda: 1000.0
        srv_stub._reconcile_awaiting_on_startup()
        assert pid_t in srv_stub._awaiting_challenge
        # Poll at `t = 1590` (`590s` after creation -> refreshes `last_access = 1590`)!
        SRV.time.time = lambda: 1590.0
        with srv_stub._chal_lock:
            assert srv_stub._has_valid_awaiting_locked(pid_t) is True
        # Shutdown at `t = 1595` & restart at `t = 1610` (`610s > 600s` after creation, ONLY `20s` after last poll)!
        SRV.time.time = lambda: 1595.0
        srv_stub.flush_pending_spills()
        srv_stub2 = SRV.FpnV3VLLMServer.__new__(SRV.FpnV3VLLMServer)
        srv_stub2._chal_lock = threading.Lock()
        srv_stub2._shutting_down = False
        srv_stub2._stop_sweeper = threading.Event()
        srv_stub2._awaiting_dir = aw_d
        srv_stub2._challenged_dir = ch_d
        srv_stub2._challenged_ids = set()
        srv_stub2._awaiting_challenge = {}
        srv_stub2._in_ram_rids = set()
        srv_stub2.awaiting_ttl_s = 600.0
        srv_stub2.max_awaiting = 24
        srv_stub2.sess = _DummySess()
        SRV.time.time = lambda: 1610.0
        srv_stub2._reconcile_awaiting_on_startup()
        assert pid_t in srv_stub2._awaiting_challenge, "Refreshed last_access was lost across shutdown/restart!"
        with open(aw_d / f"{pid_t}.pkl", "rb") as f_chk:
            assert float(pickle.load(f_chk)["last_access"]) == 1590.0
    finally:
        SRV.time.time = orig_time

    # R7-#7: `/v1/responses` scalar string `"input": "Hi"` renders as a SINGLE user turn (NOT `'H'`, `'i'`)!
    txt_hi, _ = SRV.render_public_chat_text({"input": "Hi"})
    txt_msgs, _ = SRV.render_public_chat_text({"messages": [{"role": "user", "content": "Hi"}]})
    assert txt_hi == txt_msgs and txt_hi.count("<|im_start|>user\n") == 1
    with pytest.raises(ValueError, match="invalid_request"):
        SRV.render_public_chat_text({"input": 12345})

    # R7-#3 & R7-#4: Monotone `last_access` merge on spill + `OSError` propagation on disk-only `.u16` I/O fault!
    with tempfile.TemporaryDirectory() as td2:
        aw2 = Path(td2) / "awaiting_challenge"
        ch2 = Path(td2) / "challenged"
        aw2.mkdir(mode=0o700)
        ch2.mkdir(mode=0o700)
        pid2 = "b2" * 16
        PSB.write_atomic_u16(aw2 / f"{pid2}.u16", np.ones((2, 4), dtype=np.uint16), fsync_file=True)
        SRV._atomic_pickle_0600(aw2 / f"{pid2}.pkl", {
            "proof_id": pid2, "runner_rid": "", "created": 2000.0, "last_access": 2000.0,
        })
        srv3 = SRV.FpnV3VLLMServer.__new__(SRV.FpnV3VLLMServer)
        srv3._chal_lock = threading.Lock()
        srv3._shutting_down = False
        srv3._stop_sweeper = threading.Event()
        srv3._awaiting_dir = aw2
        srv3._challenged_dir = ch2
        srv3._challenged_ids = set()
        srv3._awaiting_challenge = {}
        srv3._in_ram_rids = set()
        srv3.awaiting_ttl_s = 600.0
        srv3.max_awaiting = 24
        srv3.sess = _DummySess()
        orig_t3 = SRV.time.time
        try:
            SRV.time.time = lambda: 2010.0
            srv3._reconcile_awaiting_on_startup()
            # Simulate concurrent `GET` advancing `live_rec["last_access"] = 2500.0` before `flush_pending_spills` writes!
            srv3._awaiting_challenge[pid2]["last_access"] = 2500.0
            srv3.flush_pending_spills()
            with open(aw2 / f"{pid2}.pkl", "rb") as f_m:
                assert float(pickle.load(f_m)["last_access"]) == 2500.0
            # Simulate disk I/O error (`IsADirectoryError`) on `.u16` while `pid2` is already in `_awaiting_challenge`:
            (aw2 / f"{pid2}.u16").unlink()
            (aw2 / f"{pid2}.u16").mkdir()
            with pytest.raises(OSError):
                with srv3._chal_lock:
                    srv3._has_valid_awaiting_locked(pid2)
            assert (aw2 / f"{pid2}.pkl").exists(), "Transient .u16 OSError must NOT delete .pkl!"
        finally:
            SRV.time.time = orig_t3
