#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C3-Dense on the ONE unified circuit: cross-family dense attention variants + zero-duplicate vLLM weight VRAM.

1. Family parsing of the unified commitment: exact Llama-3 piecewise RoPE (HF `_compute_llama3_parameters`), Qwen2
   `max_window_layers`, Mistral SWA, fail-closed on unsupported RoPE types; bias / window leaf words.
2. First-party self-consistent cheats on dense families are REJECTED: dropping the QKV bias (Qwen2.5), attending
   outside / truncating inside a committed sliding window, cross-family `model_id` substitution.
3. Phase-1 single-column perturbation scan over the unified circuit with bias + SWA active AND gated off (Llama-3):
   ZERO under-constrained columns.
4. `VllmResidentWeights.from_vllm_worker` shares storage with the resident vLLM parameters (0 weight copies) and
   reproduces the `NativeCheckpointWeights` (offline daemon) `trace_root` bit-for-bit through the ONE trace builder.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "prover", ROOT / "serve", ROOT / "verifier" / "python", ROOT / "tests" / "audit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prover.fpn_prover.backend import cuda_engine as CE  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402
from prover.fpn_prover.runtime import synthetic_ckpt as SC  # noqa: E402

C3_ENV = FTC.FullInferenceEnvelope(
    menv=FMC.ModelEnvelope(t_o=4, k_tile=64, head_dim_max=16, s_k_max=2, weight_tree_depth=10, sys_blocks=1),
    tok_bits=7, t_pad=32, max_q_heads=32, trace_tree_depth=12, dfa_tree_depth=11, dfa_state_bits=5,
    m_emb=32, m_attn=2, m_mlp=2, m_gen=2, max_dfa_vis=8, hist_blocks=4,
)
SWA_WIN = 8
GEO = SC.SynthGeom(d_model=16, vocab=48, n_layers=2, n_q=2, n_kv=1, head_dim=8, d_ff=80, eos_id=41)
SYS, REQ = [3, 5, 7], list(range(11, 25))
COT, VIS, STOP = [25, 26, 46], [28, 29], [41]


def _eng():
    return CE.CudaEngine() if os.environ.get("FPN_GPU") == "1" else CE.HostEngine()


def _prove(stmt, wit, *, force: bool = False):
    old = Z.FORCE
    Z.FORCE = force
    try:
        return LV3.compile_and_prove_llm_v3(C3_ENV, stmt, wit, engine=_eng(), queries=128)
    finally:
        Z.FORCE = old


_MC: dict = {}


def _commit(family: str, seed: int, *, window: int | None = None) -> FMC.MoEModelCommitment:
    key = (family, seed, window)
    if key not in _MC:
        with tempfile.TemporaryDirectory() as td:
            ck = SC.write_ckpt(family, Path(td) / family, seed=seed, geom=GEO)
            if window is not None:
                cfg = json.loads((ck / "config.json").read_text())
                cfg.update(sliding_window=window, use_sliding_window=True, max_window_layers=0)
                (ck / "config.json").write_text(json.dumps(cfg))
            _MC[key] = FMC.MoEModelCommitment.build_from_safetensors(
                ck, C3_ENV.menv, max_layers=C3_ENV.max_layers, max_rope_pos=C3_ENV.t_pad, sys_tokens=SYS,
                think_end_id=46, tool_end_id=47)
    return _MC[key]


def _case(mc, **attn_cheat):
    pytest.importorskip("torch")
    return FW.build_unified_case(C3_ENV, mc, req_tokens=REQ, cot_tokens=COT, vis_tokens=VIS, stop_tokens=STOP,
                                 attn_cheat=attn_cheat or None)


# ---------------------------------------------------------------------------------------------------------------
# 1. Family parsing (RoPE, windows) + leaf words
# ---------------------------------------------------------------------------------------------------------------
def test_llama3_rope_piecewise_windows_and_fail_closed():
    rs = dict(SC.LLAMA31_ROPE, factor=32.0)
    hd, theta = 8, 500000.0
    base = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    got, msc, smm = FMC.rope_frequencies({"rope_scaling": rs}, hd, theta)
    wl = 2 * math.pi / base
    # head_dim=8, theta=5e5, old_ctx=8192 -> wavelengths [6.3, 167, 4.4e3, 1.2e5]: high, high, MEDIUM, LOW
    assert wl[1] < 2048 and 2048 <= wl[2] <= 8192 and wl[3] > 8192 and msc == 1.0 and smm == 1.0
    np.testing.assert_allclose(got[:2], base[:2], rtol=0, atol=0)
    np.testing.assert_allclose(got[3], base[3] / 32.0, rtol=1e-12)
    sm = (8192.0 / wl[2] - 1.0) / (4.0 - 1.0)
    np.testing.assert_allclose(got[2], (1 - sm) * base[2] / 32.0 + sm * base[2], rtol=1e-12)
    lin, _, _ = FMC.rope_frequencies({"rope_scaling": {"rope_type": "linear", "factor": 8.0}}, hd, 10000.0)
    np.testing.assert_allclose(lin, 1.0 / (10000.0 ** (np.arange(0, hd, 2) / hd)) / 8.0, rtol=1e-12)
    with pytest.raises(NotImplementedError):
        FMC.rope_frequencies({"rope_scaling": {"rope_type": "dynamic", "factor": 2.0}}, hd, 10000.0)
    # committed tables differ between Llama-3 scaling and plain RoPE
    mc_l, mc_q = _commit("llama3", 302), _commit("dense", 301)
    assert not np.array_equal(mc_l.rope_cos_q13[:, :8], mc_q.rope_cos_q13[:, :8])
    # Qwen2 SWA only on layers >= max_window_layers; Mistral SWA everywhere
    with tempfile.TemporaryDirectory() as td:
        ck = SC.write_ckpt("qwen2", Path(td) / "q", seed=1, geom=GEO)
        cfg = json.loads((ck / "config.json").read_text())
        cfg.update(use_sliding_window=True, sliding_window=4096, max_window_layers=1)
        (ck / "config.json").write_text(json.dumps(cfg))
        meta, read_layer, _t, _c = FMC._stream_moe_logical_model(ck)
        assert [read_layer(li)["attn_win"] for li in range(meta["n_layers"])] == [0, 4096]
    mc_m = _commit("mistral", 304, window=SWA_WIN)
    assert [int(m["attn_win"]) for m in mc_m.layer_meta] == [SWA_WIN, SWA_WIN]


def test_bias_and_window_leaf_words():
    menv = C3_ENV.menv
    rng = np.random.default_rng(7)
    words = rng.integers(0, 1 << 60, size=(3, menv.n_w_blocks * 8), dtype=np.uint64)
    words[:, menv.n_w_data_blocks * 8 + 12:] = 0
    same = FMC.apply_attn_bias_words(menv, words, np.zeros(3, dtype=np.int64), np.zeros((3, menv.t_o), dtype=np.int64))
    assert same is words
    bias = np.array([[1, -2, 3, -8192], [0, 0, 0, 0], [5, 6, 7, 8]], dtype=np.int64)
    w2 = FMC.apply_attn_bias_words(menv, words, np.array([70, 0, 33]), np.where(np.array([[1], [0], [1]]) == 1, bias, 0))
    base = menv.n_w_data_blocks * 8 + 8
    assert int(w2[0, base + FMC.W_BIAS_EB_LANE]) == 70 and int(w2[1, base + FMC.W_BIAS_EB_LANE]) == 0
    assert int(w2[0, base + FMC.W_BIAS_PACK_LANE0]) == int(FMC.P2M.pack4_i15(bias[0])[0])
    nw = np.zeros(menv.n_norm_blocks * 8, dtype=np.uint64)
    assert FMC.apply_norm_win_word(menv, nw, 0) is nw
    nw2 = FMC.apply_norm_win_word(menv, nw, 4096)
    assert int(nw2[menv.n_vec_data_blocks * 8 + menv.n_qk_words + FMC.NORM_WIN_LANE]) == 4096


# ---------------------------------------------------------------------------------------------------------------
# 2. Honest SWA family + negative soundness of self-consistent first-party cheats
# ---------------------------------------------------------------------------------------------------------------
def _capture_failing_tags(stmt, wit) -> list[str]:
    import test_llm_v3_soundness_audit as AUD
    old = Z.FORCE
    Z.FORCE = True
    try:
        cir = AUD._capture_built_circuit(C3_ENV, stmt, wit)
    finally:
        Z.FORCE = old
    ok, bad = AUD._eval_scalar_checks(cir, idx_cache=AUD._precompute_audit_index(cir))
    assert not ok
    return [str(b) for b in bad]


def _assert_rejected(stmt, wit, expect_tag_prefixes: tuple[str, ...], label: str):
    bad = _capture_failing_tags(stmt, wit)
    assert any(any(tp in b for tp in expect_tag_prefixes) for b in bad), f"{label}: targeted constraint did not fire: {bad[:12]}"
    art = _prove(stmt, wit, force=True)
    ok, msg, _, _ = LV3.verify_llm_v3_dual(art, stmt)
    assert not ok and msg.startswith("REJECTED"), f"{label} MUST be rejected, got {msg}"


def test_swa_family_honest_and_window_cheats_rejected():
    mc = _commit("mistral", 304, window=SWA_WIN)
    _tr, _dt, stmt, wit, _f = _case(mc)
    assert all(int(o["attn_win"]) == SWA_WIN for o in wit.attn_norm_open)
    art = _prove(stmt, wit)
    d_env, r_env = LV3.compile_llm_v3_descriptor_and_root(C3_ENV)
    ok, msg, _, _ = LV3.verify_llm_v3_dual(art, stmt, expected_desc=d_env, expected_circuit_root=r_env)
    assert ok, msg
    # attend OUTSIDE the committed window / truncate INSIDE it (degraded engine's own self-consistent trace)
    for win, label in ((10 ** 6, "attend outside sliding window"), (2, "truncate inside sliding window")):
        _t2, _d2, st2, w2, _f2 = _case(mc, window_override=win)
        _assert_rejected(st2, w2, ("atn.lps", "atn.dlnsl", "atn.wv_div", "atn.oa_eq_wv", "atn.lse"), label)


def test_omitting_qkv_bias_on_qwen25_rejected():
    mc = _commit("qwen2", 303)
    _tr, _dt, stmt, wit, _f = _case(mc, omit_qkv_bias=True)
    _assert_rejected(stmt, wit, ("atn.qr_wq", "atn.kr_wk", "atn.vprod_wv", "atn.wq", "atn.wk", "atn.wv"),
                     "Qwen2.5 without QKV bias")


def test_cross_family_model_id_swap_rejected():
    mc_q = _commit("dense", 301)
    _tr, _dt, stmt_l, wit_l, _f = _case(_commit("llama3", 302))
    stmt_bad = copy.deepcopy(stmt_l)
    stmt_bad.model_id = mc_q.model_id  # Llama-3 execution claiming the Qwen3 `model_id`
    art = _prove(stmt_bad, wit_l, force=True)
    ok, msg, _, _ = LV3.verify_llm_v3_dual(art, stmt_bad)
    assert not ok and msg.startswith("REJECTED"), f"cross-family swap MUST be rejected, got {msg}"


# ---------------------------------------------------------------------------------------------------------------
# 3. Phase-1 single-column perturbation scan (bias + SWA active, and both gated off)
# ---------------------------------------------------------------------------------------------------------------
def _perturbation_scan(stmt, wit) -> list[str]:
    import test_llm_v3_soundness_audit as AUD
    P = AUD.P
    cir = AUD._capture_built_circuit(C3_ENV, stmt, wit)
    idx_cache = AUD._precompute_audit_index(cir)
    ok0, bad0 = AUD._eval_scalar_checks(cir, idx_cache=idx_cache)
    assert ok0, f"honest baseline failed audit evaluator: {bad0[:10]}"
    ph1 = [v for v in cir.vecs if v.phase == 1 and not v.is_ext and v.vals is not None]
    unflagged = []
    for v in ph1:
        orig = np.asarray(v.vals).copy()
        orig_u64 = np.array([int(x) % P for x in orig.reshape(-1)], dtype=np.uint64)
        n = len(orig_u64)
        for r_idx in sorted({0, max(0, n - 1)}):
            caught = False
            for delta in (1, 1000003):
                mut = orig_u64.copy()
                mut[r_idx] = np.uint64((int(orig_u64[r_idx]) + delta) % P)
                v.vals = mut.reshape(orig.shape)
                ok_m, _ = AUD._eval_scalar_checks(cir, only_vec_id=v.id, idx_cache=idx_cache)
                if not ok_m:
                    caught = True
                    break
            v.vals = orig
            if not caught:
                unflagged.append(f"{v.name}[row={r_idx}/{n}]")
    return unflagged


def test_attention_phase1_perturbation_scan_zero_underconstrained():
    _tr, _dt, stmt_h, wit_h, _f = _case(_commit("qwen2", 404, window=SWA_WIN))   # bias (hb = 1) + active window
    assert all(int(o["eb_biased"]) != 0 for o in wit_h.attn_wq_open) and int(wit_h.attn_norm_open[0]["attn_win"]) == SWA_WIN
    bad_h = _perturbation_scan(stmt_h, wit_h)
    assert not bad_h, f"under-constrained Phase-1 columns (bias+SWA): {bad_h[:20]}"
    _tr, _dt, stmt_l, wit_l, _f = _case(_commit("llama3", 302))    # hb = 0, win = 0, has_qk_norm = 0 (gated off)
    bad_l = _perturbation_scan(stmt_l, wit_l)
    assert not bad_l, f"under-constrained Phase-1 columns (gated-off): {bad_l[:20]}"


# ---------------------------------------------------------------------------------------------------------------
# 4. Zero-duplicate vLLM weight VRAM: `VllmResidentWeights` shares storage & matches the native decode bit-for-bit
# ---------------------------------------------------------------------------------------------------------------
def test_vllm_resident_weights_zero_copy_and_bit_identical_trace_root(tmp_path):
    torch = pytest.importorskip("torch")
    from torch import nn
    from prover.fpn_prover.runtime import unified_trace as UT
    from prover.fpn_prover.runtime import unified_weights as UW

    ck = SC.write_ckpt("qwen2", tmp_path / "q2", seed=99, geom=GEO)
    st = FMC.SafetensorsDir(ck)
    cfg = json.loads((ck / "config.json").read_text())
    nL, d, n_q, n_kv, hd, d_ff, V = GEO.n_layers, GEO.d_model, GEO.n_q, GEO.n_kv, GEO.head_dim, GEO.d_ff, GEO.vocab
    d_q, d_kv = n_q * hd, n_kv * hd
    V_pad = 64

    def T(name):
        return torch.from_numpy(np.frombuffer(st.raw(name), dtype=np.uint16).reshape(st.shape(name)).copy()).view(torch.bfloat16)

    class _Lin(nn.Module):
        def __init__(self, w, b=None):
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.bias = None if b is None else nn.Parameter(b, requires_grad=False)

    class _Norm(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)

    class _Layer(nn.Module):
        def __init__(self, li):
            super().__init__()
            p = f"model.layers.{li}"
            self.input_layernorm = _Norm(T(f"{p}.input_layernorm.weight"))
            self.post_attention_layernorm = _Norm(T(f"{p}.post_attention_layernorm.weight"))
            self.self_attn = nn.Module()
            self.self_attn.qkv_proj = _Lin(torch.cat([T(f"{p}.self_attn.{n}_proj.weight") for n in "qkv"], 0).contiguous(),
                                           torch.cat([T(f"{p}.self_attn.{n}_proj.bias") for n in "qkv"], 0).contiguous())
            self.self_attn.o_proj = _Lin(T(f"{p}.self_attn.o_proj.weight"))
            self.mlp = nn.Module()
            self.mlp.gate_up_proj = _Lin(torch.cat([T(f"{p}.mlp.gate_proj.weight"), T(f"{p}.mlp.up_proj.weight")], 0).contiguous())
            self.mlp.down_proj = _Lin(T(f"{p}.mlp.down_proj.weight"))

    class _VllmQwen2(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), dict(cfg))()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Layer(li) for li in range(nL)])
            emb_pad = torch.zeros((V_pad, d), dtype=torch.bfloat16)
            emb_pad[:V] = T("model.embed_tokens.weight")
            self.model.embed_tokens = _Norm(emb_pad)
            self.model.norm = _Norm(T("model.norm.weight"))
            lm_pad = torch.zeros((V_pad, d), dtype=torch.bfloat16)
            lm_pad[:V] = T("lm_head.weight")
            self.lm_head = _Norm(lm_pad)

    class _Worker:
        def __init__(self, m):
            self.model_runner = type("R", (), {"model": m})()

    vmodel = _VllmQwen2()
    param_bytes_before = sum(p.numel() * p.element_size() for p in vmodel.parameters())
    wv = UW.VllmResidentWeights.from_vllm_worker(_Worker(vmodel))
    wn = UW.NativeCheckpointWeights(ck, device="cpu")
    # (a) ZERO copies: every projection matrix & lm_head is a view into a resident vLLM parameter's storage
    esz = 2
    for li, layer in enumerate(vmodel.model.layers):
        L = wv.layer(li)
        qkv, gu = layer.self_attn.qkv_proj, layer.mlp.gate_up_proj
        assert L["wq"].data_ptr() == qkv.weight.data_ptr()
        assert L["wk"].data_ptr() == qkv.weight.data_ptr() + d_q * d * esz
        assert L["wv"].data_ptr() == qkv.weight.data_ptr() + (d_q + d_kv) * d * esz
        assert L["bq"].data_ptr() == qkv.bias.data_ptr() and L["bv"].data_ptr() == qkv.bias.data_ptr() + (d_q + d_kv) * esz
        assert L["sg"].data_ptr() == gu.weight.data_ptr() and L["su"].data_ptr() == gu.weight.data_ptr() + d_ff * d * esz
        assert L["wo"].data_ptr() == layer.self_attn.o_proj.weight.data_ptr()
    spans = [(int(p.data_ptr()), int(p.data_ptr()) + p.numel() * p.element_size()) for p in vmodel.parameters()]
    for ptr in wv.weight_storage_ptrs():
        assert any(lo <= ptr < hi for lo, hi in spans), f"weight at {ptr:#x} is NOT inside a vLLM parameter"
    assert sum(p.numel() * p.element_size() for p in vmodel.parameters()) == param_bytes_before
    # (b) bit-identical tensors and `trace_root` vs the offline native-decode weights (prover daemon)
    for li in range(nL):
        for k in ("wq", "wk", "wv", "wo", "sg", "su", "bq", "bk", "bv"):
            assert torch.equal(wv.layer(li)[k].cpu(), wn.layer(li)[k].cpu()), (li, k)
    assert torch.equal(wv.lm_rows([5, 7]).cpu(), wn.lm_rows([5, 7]).cpu())
    mc = FMC.MoEModelCommitment.build_from_safetensors(ck, C3_ENV.menv, max_layers=C3_ENV.max_layers,
                                                       max_rope_pos=C3_ENV.t_pad, sys_tokens=SYS)
    rng = np.random.default_rng(5)
    n_prompt, gen = 17, [25, 26, 28, 41]
    n = n_prompt + len(gen) - 1
    rec = UT.EngineRecord(
        tokens=[], n_prompt=n_prompt, gen_tokens=gen,
        h_in=[rng.standard_normal((n, d)).astype(np.float32) for _ in range(nL + 1)],
        h_mid=[rng.standard_normal((n, d)).astype(np.float32) for _ in range(nL)],
        o_attn=[rng.standard_normal((n, d_q)).astype(np.float32) for _ in range(nL)],
        lse=[rng.uniform(0.5, 3.0, (n, n_q)).astype(np.float32) for _ in range(nL)],
        q_post=[rng.standard_normal((n, d_q)).astype(np.float32) for _ in range(nL)],
        ffn=[{"a_shared": (rng.standard_normal((n, d_ff)) * 0.3).astype(np.float32)} for _ in range(nL)])
    seed = bytes(range(32))
    r_v, _ = UT.build_unified_trace(C3_ENV, mc, rec, wv, salt_seed=seed, root_only=True)
    tr_n = UT.build_unified_trace(C3_ENV, mc, rec, wn, salt_seed=seed)
    assert tuple(r_v) == tuple(tr_n.trace_root)
    # the bias is genuinely applied (dropping it changes `k_raw` and therefore `trace_root`)
    wnb = UW.NativeCheckpointWeights(ck, device="cpu")
    for li in range(nL):
        L = wnb.layer(li)
        L["bq"] = L["bk"] = L["bv"] = None
    r_nb, _ = UT.build_unified_trace(C3_ENV, mc, rec, wnb, salt_seed=seed, root_only=True)
    assert tuple(r_nb) != tuple(r_v)
