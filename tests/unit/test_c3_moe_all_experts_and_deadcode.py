#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C3: the ONE unified `LLM_INFERENCE_V2` circuit for Dense + Sparse-MoE + Sinks + YaRN + MLA,
100% all-expert commitment, and legacy retirement.

Synthetic but REAL checkpoints (sharded safetensors written byte-for-byte in the native formats) for:
  (a) dense Qwen3-style (`is_moe = 0`, dense MLP in the shared slot);
  (b) Qwen3-MoE-FP8: native FP8 E4M3 + `weight_scale_inv` block scales, E = 128, top-8, softmax renorm, 0 shared;
  (c) gpt-oss-MXFP4: MXFP4 E2M1 + UE8M0 scales, E = 32, top-4, router / expert biases, clamped GLU, q/k/v/o bias,
      attention sinks, YaRN RoPE (factor 32, `truncate = false`, attention factor `0.1 ln 32 + 1`);
  (d) GLM / DeepSeek-V3-style: MLA (`q_a -> q_a_layernorm -> q_b`, `kv_a_with_mqa -> kv_a_layernorm -> kv_b`), first
      dense layer, sigmoid + e_score_correction_bias, routed scaling, shared expert;
  (e) DeepSeek-V2-Lite-style: MLA with direct `q_proj` (`q_lora_rank = 0`), softmax over ALL experts (no renorm),
      2 shared experts, layer-0 dense.

Checks:
  1. `MoEModelCommitment.verify_leaf_manifest_against_safetensors` (unified layout): 100% scalar coverage, 0 gaps /
     overlaps, every routed expert of every layer committed, native-format codes, tamper detection, all 5 families;
  2. ONE byte-identical `CircuitDesc` + `circuit_root` of the full `llm_v3` circuit across ALL of (a)-(e)
     (`attn_kind` in {0, 1} is a private committed cfg bit);
  3. full end-to-end `llm_v3` proofs of (a)-(e) (token chain, EMB, attention incl. sinks / o-bias / YaRN / MLA latent
     pipelines, unified MoE FFN, lm_head) VERIFIED by Rust `fpn-verify` AND the detached Python verifier, fixed 8 MiB
     container, 38 public scalars (0 `n_tok`, 0 `eos_id`, 0 architecture fields); cross-family `model_id` swap REJECTED;
  4. self-consistent cheats (degraded engine runs ALL layers and emits its own reply): int4 tail expert #127,
     top-8 -> top-4, non-top-k routing, skipped shared / dense FFN slot, zeroed DeepSeek shared experts, dropped /
     tampered attention sinks, dropped YaRN concentration, MLA without `kv_a_layernorm`, tampered MLA latent, truncated
     context -- the honest prover refuses each, and forced forgeries are REJECTED by both verifiers;
  5. Phase-1 single-column perturbation scan of the unified circuit: 0 under-constrained columns for BOTH
     `attn_kind == 0` (gpt-oss) and `attn_kind == 1` (DeepSeek-V2, GLM);
  6. attention-sink partition gadget proof + forgery rejection;
  7. legacy `flashprove_next` package fully retired;
  8. PageStore bridge (GQA and MLA): the unified trace is built from bf16 rows with the residual stream NEVER recomputed;
  9. exact HF / vLLM YaRN frequencies + attention factor, `signed_i14` RoPE headroom.

    python3 -m prover.fpn_prover.backend.build_ext   # optional native accelerator (strongly recommended)
    python3 -m pytest -q tests/unit/test_c3_moe_all_experts_and_deadcode.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "verifier" / "python", ROOT / "tests" / "audit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fpn_verify_ref.relation2 import verify_relation2 as py_verify_r2  # noqa: E402
from fpn_verify_ref.verify import Reject  # noqa: E402
from prover.fpn_prover.backend import cuda_engine as CE  # noqa: E402
from prover.fpn_prover.backend import relation2 as R2  # noqa: E402
from prover.fpn_prover.circuit import dsl as G  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402
from prover.fpn_prover.circuit import llm_v3_gadgets as LG  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.circuit import llm_v3_moe as MOE  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402

RUST_BIN = ROOT / "core" / "target" / "release" / "fpn-verify"
MENV = FMC.ModelEnvelope(t_o=8, k_tile=64, head_dim_max=16, s_k_max=2, weight_tree_depth=13, sys_blocks=1,
                         mla_kv_lat_max=16, mla_q_lat_max=16)
ENV = FTC.FullInferenceEnvelope(menv=MENV, tok_bits=7, t_pad=32, max_q_heads=32, trace_tree_depth=13, dfa_tree_depth=9,
                                dfa_state_bits=2, m_emb=32, m_attn=2, m_mlp=2, m_gen=2, hist_blocks=4,
                                max_layers=64)
SEED = (11, 22, 33, 44)
FAMILIES = ("dense", "llama3", "qwen2", "mistral", "qwen3moe_fp8", "gptoss_mxfp4", "glm_sigmoid_shared",
            "deepseek_v2_softmax")

# =====================================================================================================================
# Synthetic native-format checkpoints (shared production-path writer)
# =====================================================================================================================
from prover.fpn_prover.runtime import synthetic_ckpt as SC  # noqa: E402

D, V, NL, NQ, NKV, HD = 32, 24, 2, 2, 1, 16
GPTOSS_YARN = SC.GPTOSS_YARN
_bf = SC.bf16


def write_ckpt(family: str, out: Path, seed: int = 0) -> Path:
    return SC.write_ckpt(family, out, seed=seed, geom=SC.SynthGeom(d_model=D, vocab=V, n_layers=NL, n_q=NQ, n_kv=NKV,
                                                                    head_dim=HD, d_ff=96, eos_id=3))


# =====================================================================================================================
# Fixtures & helpers
# =====================================================================================================================
_SEED = {"dense": 0, "qwen3moe_fp8": 1, "gptoss_mxfp4": 2, "glm_sigmoid_shared": 3, "deepseek_v2_softmax": 4,
         "llama3": 5, "qwen2": 6, "mistral": 7}   # stable per-family seeds (independent of FAMILIES order)
GQA_FAMILIES = ("dense", "llama3", "qwen2", "mistral", "qwen3moe_fp8", "gptoss_mxfp4")
SYS = [5, 6]
REQ = list(range(7, 15))
COT, VIS, STOP = [15, 16, 22], [17, 18], [3]     # think_end_id = V - 2 = 22, eos_id = 3 (private)


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    base = tmp_path_factory.mktemp("c3ckpt")
    return {f: write_ckpt(f, base / f, seed=_SEED[f]) for f in FAMILIES}


_MC: dict = {}


@pytest.fixture(scope="module")
def commits(ckpts):
    for f in FAMILIES:
        if f not in _MC:
            _MC[f] = FMC.MoEModelCommitment.build_from_safetensors(ckpts[f], MENV, max_layers=ENV.max_layers,
                                                                   max_rope_pos=ENV.t_pad, sys_tokens=SYS)
    return _MC


def _case(mc, ffn_cheat=None, attn_cheat=None):
    pytest.importorskip("torch")
    return FW.build_unified_case(ENV, mc, req_tokens=REQ, cot_tokens=COT, vis_tokens=VIS, stop_tokens=STOP,
                                 ffn_cheat=ffn_cheat, attn_cheat=attn_cheat)


def _engine():
    """GPU engine when `FPN_GPU=1`, else C++ host-emulation commitment engine."""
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


def _need_rust():
    if not RUST_BIN.exists():
        r = subprocess.run(["cargo", "build", "--release"], cwd=ROOT / "core", capture_output=True, text=True)
        if r.returncode != 0 or not RUST_BIN.exists():
            pytest.skip("Rust fpn-verify unavailable")


def _verify_dual(art, stmt, pub: bytes | None = None, root: bytes | None = None) -> str:
    pub = stmt.public_inputs_bytes() if pub is None else pub
    root = art.circuit_root if root is None else root
    try:
        v_py = py_verify_r2(art.container, art.desc, raw_pub=pub, expected_circuit_root=root,
                            expected_stmt_digest=stmt.digest())
    except Reject as e:
        v_py = f"REJECTED: {e.code}"
    with tempfile.TemporaryDirectory() as td:
        pc, pd, pp = Path(td) / "proof.fpn2", Path(td) / "desc.bin", Path(td) / "pub.bin"
        pc.write_bytes(art.container)
        pd.write_bytes(art.desc)
        pp.write_bytes(pub)
        res = subprocess.run([str(RUST_BIN), str(pc), "--circuit-desc", str(pd), "--public-inputs", str(pp),
                              "--circuit-root", root.hex(), "--stmt-digest", stmt.digest().hex()],
                             capture_output=True, text=True, timeout=600)
        v_rs = (res.stdout.strip() or res.stderr.strip()).splitlines()[-1]
    assert v_rs == v_py, f"Rust ({v_rs}) != Python ({v_py})"
    return v_rs


def _desc(stmt, wit):
    old = Z.FORCE
    Z.FORCE = True
    try:
        return LV3.compile_and_prove_llm_v3(ENV, stmt, wit, _desc_only=True)
    finally:
        Z.FORCE = old


# =====================================================================================================================
# 1. 100% all-expert multi-format commitment (unified layout)
# =====================================================================================================================
def test_moe_commitment_all_experts_scalar_for_scalar_reconciliation(ckpts, commits):
    exp_E = {"dense": (0, 0), "llama3": (0, 0), "qwen2": (0, 0), "mistral": (0, 0), "qwen3moe_fp8": (128, 128), "gptoss_mxfp4": (32, 32), "glm_sigmoid_shared": (0, 64),
             "deepseek_v2_softmax": (0, 64)}
    for f in FAMILIES:
        mc = commits[f]
        rep = mc.verify_leaf_manifest_against_safetensors(ckpts[f])
        assert rep["coverage_pct"] == 100.0 and rep["gaps_or_overlaps"] == 0, (f, rep)
        assert rep["merkle_root_rebuilt_verified"] and rep["native_digest_verified"]
        assert rep["hf_total_scalars"] == rep["value_verified_scalars"] > 0
        for li, E in enumerate(exp_E[f]):
            meta = mc.layer_meta[li]
            assert meta["n_experts"] == E
            m = (mc.tile_meta[:, 1] == li) & np.isin(mc.tile_meta[:, 0], [FMC.OP_EGATE, FMC.OP_EUP, FMC.OP_EDOWN])
            assert sorted(set(mc.tile_expert[m].tolist())) == list(range(E))
            for e in (0, E - 1) if E else ():
                for kind in ("gate", "up", "down"):
                    assert int(mc.tile_expert[mc.expert_tile_idx(li, False, kind, e, 0)]) == e
            if f not in SC.DENSE_FAMILIES and (f == "qwen3moe_fp8" or f == "gptoss_mxfp4" or li == 1):
                assert meta["is_moe"] == 1 and mc.tile_meta[meta["l_base"] + meta["router_off"], 0] == FMC.OP_ROUTER
            # dense-ABI attention block: l * attn_tpl + {q,k,v,o}_off
            if mc.cfg_vals["attn_kind"] == 0:
                for op, off in ((FMC.OP_Q, meta["q_off"]), (FMC.OP_O, meta["o_off"])):
                    assert mc.tile_meta[li * mc.geom.tiles_per_layer + off, 0] == op
        fmts = set(mc.tile_meta[:, 5].tolist())
        if f == "qwen3moe_fp8":
            assert FMC.FORMAT_FP8_E4M3 in fmts
        if f == "gptoss_mxfp4":
            assert FMC.FORMAT_MXFP4_E2M1 in fmts and mc.layer_meta[0]["has_bias"] == 1
            assert any(int(v) == FMC.VK_SINKS for v in mc.vec_meta[:, 0])
            assert all(m_["has_sink"] == 1 and m_["has_o_bias"] == 1 for m_ in mc.layer_meta)
            assert int(np.count_nonzero(mc.tile_bias_eb)) > 0
        if f == "glm_sigmoid_shared":
            assert mc.layer_meta[1]["use_cbias"] == 1 and mc.layer_meta[1]["has_shared"] == 1
            assert {FMC.OP_Q_A, FMC.OP_Q_B, FMC.OP_KV_A, FMC.OP_KV_B} <= set(mc.tile_meta[:, 0].tolist())
            assert mc.cfg_vals["attn_kind"] == 1
        # private cfg leaf: dense cfg ABI (hidden sys tokens, private eos / think_end) + MoE ext
        w = mc.cfg_leaf_words()
        assert len(w) == FMC.moe_n_cfg_blocks(MENV) * 8 and int(w[40]) == SYS[0] + 1 and int(w[24]) == 3
    assert len({commits[f].model_id for f in FAMILIES}) == len(FAMILIES)
    d = ckpts["qwen3moe_fp8"]
    st = FMC.SafetensorsDir(d)
    nm = "model.layers.1.mlp.experts.127.down_proj.weight"
    meta = st._hdr[nm]
    raw = bytearray(meta["file"].read_bytes())
    raw[meta["off"]] ^= 0x01
    tampered = Path(tempfile.mkdtemp()) / "q"
    tampered.mkdir()
    for p_ in d.iterdir():
        (tampered / p_.name).write_bytes(raw if p_ == meta["file"] else p_.read_bytes())
    with pytest.raises(ValueError):
        commits["qwen3moe_fp8"].verify_leaf_manifest_against_safetensors(tampered)


def test_single_mainline_no_dense_or_switched_circuit_left():
    """Single mainline: the superseded dense-only circuit / commitment / trace paths and the `unified_moe` switch are
    gone; every family is committed by `MoEModelCommitment` and proven by the ONE unified circuit."""
    assert not (ROOT / "prover" / "fpn_prover" / "circuit" / "llm_v3_mlp.py").exists()
    assert not (ROOT / "prover" / "fpn_prover" / "runtime" / "dense_family_adapter.py").exists()
    assert not hasattr(FMC, "FullModelCommitment")
    assert "unified_moe" not in {f.name for f in __import__("dataclasses").fields(FTC.FullInferenceEnvelope)}
    assert not hasattr(FTC.FullTraceCommitment, "build_from_forward_tensors")
    from prover.fpn_prover.runtime import pagestore_bridge as PB
    for dead in ("CheckpointProjector", "build_trace_commitment_from_pagestore", "batch_build_trace_roots_from_pagestore",
                 "build_unified_trace_commitment_from_pagestore", "_fast_root_only_gpu"):
        assert not hasattr(PB, dead), dead
    offenders = []
    for top in ("prover", "integrations", "benchmarks", "tests", "serve"):
        for p_ in (ROOT / top).rglob("*.py"):
            txt = p_.read_text(encoding="utf-8")
            if p_.name != Path(__file__).name and any(k in txt for k in (
                    "unified_moe=", ".unified_moe", "unified_moe:", "dense_family_adapter", "FullModelCommitment",
                    "llm_v3_mlp")):
                offenders.append(str(p_.relative_to(ROOT)))
    assert not offenders, offenders


# =====================================================================================================================
# 2-3. ONE circuit for every family; honest end-to-end proofs VERIFIED
# =====================================================================================================================
def test_unified_llm_v3_desc_and_root_identical_across_families(commits):
    descs = {}
    for f in FAMILIES:
        _tr, _dt, stmt, wit, _fwd = _case(commits[f])
        art = _desc(stmt, wit)
        descs[f] = (hashlib.sha256(art.desc).hexdigest(), art.circuit_root, len(art.desc))
        assert len(stmt.public_vals()) == FTC.FullInferenceStatement.N_PUBLIC_VALS == 38
    print(f"[unified] circuit_root={art.circuit_root.hex()} desc_sha256={descs[f][0]} desc_bytes={len(art.desc)}")
    assert len(set(descs.values())) == 1, descs
    assert {commits[f].cfg_vals["attn_kind"] for f in FAMILIES} == {0, 1}
    # zero-trust clients compile the SAME descriptor / root from the public envelope alone
    d_env, r_env = LV3.compile_llm_v3_descriptor_and_root(ENV)
    assert hashlib.sha256(d_env).hexdigest() == descs[FAMILIES[0]][0] and r_env == descs[FAMILIES[0]][1]


_ART: dict = {}


@pytest.mark.parametrize("fam", FAMILIES)
def test_honest_unified_end_to_end_proofs_verify_rust_and_python(commits, fam):
    _need_rust()
    mc = commits[fam]
    _tr, _dt, stmt, wit, _fwd = _case(mc)
    art = LV3.compile_and_prove_llm_v3(ENV, stmt, wit, engine=_engine(), rng=np.random.default_rng(7))
    _ART[fam] = (art, stmt)
    assert len(art.container) == 8 * 1024 * 1024
    assert _verify_dual(art, stmt) == "VERIFIED", fam
    roots = {a.circuit_root for a, _ in _ART.values()}
    assert len(roots) == 1
    # 0 private fields in pub.bin: no eos_id / think_end_id / n_tok / architecture scalar is a public value
    pv = stmt.public_vals()
    assert len(pv) == 38 and pv[28] == len(REQ) and pv[29] == len(VIS)
    # cross-family swap: another family's model_id substituted in pub.bin is REJECTED
    other = commits["qwen3moe_fp8" if fam == "dense" else "dense"].model_id
    bad = FTC.FullInferenceStatement(**{**stmt.__dict__, "model_id": other})
    assert _verify_dual(art, stmt, pub=bad.public_inputs_bytes()).startswith("REJECTED"), fam


# =====================================================================================================================
# 4. Self-consistent cheats
# =====================================================================================================================
ATTACKS = {
    "int4_tail_expert_127": ("qwen3moe_fp8", {"int4_expert": 127}, None),
    "top8_to_top4": ("qwen3moe_fp8", {"drop_to_k": 4}, None),
    "fp8_scale_inv_pow2_tamper": ("qwen3moe_fp8", {"fp8_scale_pow2": True}, None),
    "route_to_non_topk_expert": ("gptoss_mxfp4", {"wrong_expert": (0, -1)}, None),
    "skip_shared_dense_ffn": ("dense", {"zero_shared": True}, None),
    "drop_attention_sinks": ("gptoss_mxfp4", None, {"drop_sink": True}),
    "tamper_attention_sinks": ("gptoss_mxfp4", None, {"sink_shift": 3.0}),
    "drop_yarn_mscale": ("gptoss_mxfp4", None, {"drop_yarn_mscale": True}),
    "truncate_context_4": ("dense", None, {"truncate_ctx": 4}),
    "mla_skip_kv_a_layernorm": ("deepseek_v2_softmax", None, {"mla_skip_kv_norm": True}),
    "mla_tamper_latent": ("glm_sigmoid_shared", None, {"mla_tamper_latent": True}),
    "deepseek_zero_shared_experts": ("deepseek_v2_softmax", {"zero_shared": True}, None),
}
FORCED = ("int4_tail_expert_127", "drop_attention_sinks", "drop_yarn_mscale", "mla_skip_kv_a_layernorm")


N_CHALLENGES = 4


def _ffn_hit(stmt, mc, cheat_rec, tok_bounds):
    """Do the in-circuit FFN draws of `stmt` land on CORRUPTED computation, i.e. a drawn `(t, l)` where the degraded
    engine's FFN record (expert set, slot set or any committed slot intermediate) differs from the honest FFN computed
    on the degraded engine's OWN sublayer input?  (Downstream of the first corruption every intermediate differs from
    the honest run, but it is honest computation on corrupted inputs, which no spot check can or should flag: comparing
    against the honest run instead would count those coordinates as hits.)"""
    items, _ = MOE.derive_unified_ffn_draws(ENV, mc, stmt.spot_seed_fp4(), tok_bounds)
    for x in items:
        c = cheat_rec[(x["t"], x["l"])]
        h = MOE.moe_reference_forward(mc, x["l"], c["ffn_in"][0], c["ffn_in"][1], None)
        if sorted(h["ids"]) != sorted(c["ids"]) or set(h["slots"]) != set(c["slots"]):
            return True
        if any(not np.array_equal(h["slots"][j]["a_q"], c["slots"][j]["a_q"]) for j in h["slots"]):
            return True
    return False


@pytest.mark.parametrize("attack", sorted(ATTACKS))
def test_self_consistent_cheats_rejected(commits, attack):
    """Each attack is a degraded engine that runs EVERY layer and emits its own self-consistent reply.  Spot checks are
    drawn in-circuit from the post-commit challenge (`c_ext`), so a single proof catches the attack only when its draws
    hit corrupted computation; we therefore run `N_CHALLENGES` independent post-commit challenges (never searched or
    filtered) and require: (i) EVERY challenge whose FFN draws hit a corrupted coordinate is refused by the honest
    prover (FFN attacks, exact hit oracle), (ii) at least one challenge is refused (all attacks), and (iii) a forced
    forgery under a refused challenge is REJECTED by both independent verifiers (selected attacks)."""
    pytest.importorskip("torch")
    import secrets as _sec

    import test_llm_v3_soundness_audit as A
    fam, fc, ac = ATTACKS[attack]
    mc = commits[fam]
    outcomes, refused_case = [], None
    for _k in range(N_CHALLENGES):
        tr, _dt, stmt, wit, fwd = FW.build_unified_case(ENV, mc, req_tokens=REQ, cot_tokens=COT, vis_tokens=VIS,
                                                        stop_tokens=STOP, ffn_cheat=fc, attn_cheat=ac,
                                                        c_ext=_sec.token_bytes(32))
        try:
            A._capture_built_circuit(ENV, stmt, wit)
            refused = False
        except Z.ProofError:
            refused = True
            refused_case = refused_case or (stmt, wit)
        hit = None
        if fc is not None:
            n_prompt = len(SYS) + len(REQ)
            tb = {"prefill_cnt": n_prompt, "decode_start": n_prompt - 1, "decode_cnt": len(COT + VIS + STOP),
                  "n_exec": tr.n_exec}
            hit = _ffn_hit(stmt, mc, fwd["moe_rec"], tb)
            assert refused or not hit, f"{attack}: drawn coordinates hit corrupted computation but were accepted"
        outcomes.append((hit, refused))
    print(f"[cheat] {attack}: (hit, refused) per independent challenge = {outcomes}")
    assert refused_case is not None, f"{attack}: never refused over {N_CHALLENGES} independent challenges"
    if attack not in FORCED:
        return
    _need_rust()
    stmt, wit = refused_case
    old = Z.FORCE
    Z.FORCE = True
    try:
        art = LV3.compile_and_prove_llm_v3(ENV, stmt, wit, engine=_engine(), rng=np.random.default_rng(9))
    finally:
        Z.FORCE = old
    assert _verify_dual(art, stmt).startswith("REJECTED"), attack


# =====================================================================================================================
# 5. Phase-1 single-column perturbation scan of the unified circuit
# =====================================================================================================================
@pytest.mark.parametrize("fam", ["dense", "qwen3moe_fp8", "gptoss_mxfp4", "deepseek_v2_softmax", "glm_sigmoid_shared"])
def test_unified_phase1_single_column_perturbation_scan(commits, fam):
    import test_llm_v3_soundness_audit as A
    P = A.P
    _tr, _dt, stmt, wit, _fwd = _case(commits[fam])
    cir = A._capture_built_circuit(ENV, stmt, wit)
    idx = A._precompute_audit_index(cir)
    ok0, bad0 = A._eval_scalar_checks(cir, idx_cache=idx)
    assert ok0, bad0[:10]
    ph1 = [v for v in cir.vecs if v.phase == 1 and not v.is_ext and v.vals is not None]
    assert len(ph1) > 1000
    unflagged = []
    for v in ph1:
        orig = np.asarray(v.vals).copy()
        o64 = np.array([int(x) % P for x in orig.reshape(-1)], dtype=np.uint64)
        for r in sorted({0, max(0, len(o64) - 1)}):
            caught = False
            for delta in (1, 1000003):
                mut = o64.copy()
                mut[r] = np.uint64((int(o64[r]) + delta) % P)
                v.vals = mut.reshape(orig.shape)
                ok, _ = A._eval_scalar_checks(cir, only_vec_id=v.id, idx_cache=idx)
                if not ok:
                    caught = True
                    break
            v.vals = orig
            if not caught:
                unflagged.append(f"{v.name}[{r}/{len(o64)}]")
    assert not unflagged, f"Under-constrained Phase-1 columns ({len(unflagged)}): {unflagged[:30]}"


UNIFIED_LOAD_BEARING = ("moe.router.box_p", "moe.ybox_p", "moe.res.p", "moe.rx_e.swiglu.p", "moe.sh_e.swiglu.p")


@pytest.mark.parametrize("fam", ["qwen3moe_fp8", "gptoss_mxfp4", "deepseek_v2_softmax"])
def test_unified_moe_load_bearing_constraint_deletion_flips(commits, fam):
    """Constraint-deletion mutation (soundness-audit Layer 1b) on the unified FFN sublayer: a witness perturbed ONLY
    in the range-checked slack of `tag` fails exactly `tag`; deleting `tag` alone flips the full circuit to ACCEPTED,
    so every listed constraint is load-bearing (router certified box, MoE output box, residual weld, activations)."""
    import test_llm_v3_soundness_audit as A
    _tr, _dt, stmt, wit, _fwd = _case(commits[fam])
    for tag in UNIFIED_LOAD_BEARING:
        cir = A._capture_built_circuit(ENV, stmt, wit)
        if not any(tg == tag for zl in cir.zeros.values() for _e, tg in zl):
            continue                       # e.g. no shared slot drawn / no routed slot on a dense layer draw
        A._bump_range_checked_slack(cir, tag)
        idx = A._precompute_audit_index(cir)
        ok, bad = A._eval_scalar_checks(cir, idx_cache=idx)
        assert not ok and bad == [f"zero:{tag}"], (fam, tag, bad[:6])
        for nv in list(cir.zeros):
            cir.zeros[nv] = [(e, tg) for (e, tg) in cir.zeros[nv] if tg != tag]
        ok2, bad2 = A._eval_scalar_checks(cir, idx_cache=idx)
        assert ok2 and bad2 == [], (fam, tag, bad2[:6])


def test_wbforge_router_logit_forgery_outside_certified_box_rejected(commits):
    """White-box witness-only forgery (`wbforge`): the forger keeps every commitment and statement honest and edits
    ONLY the prover-side router observation `y_obs` of a drawn MoE `(t, l)` so that a non-top-k expert outranks a
    certified one (i.e. outside the certified router GEMM box).  The honest prover refuses; the forced proof is REJECTED
    by Rust and the detached Python verifier, and the violated tags are the router box / dominance constraints."""
    import test_llm_v3_soundness_audit as A
    mc = commits["qwen3moe_fp8"]
    tr, _dt, stmt, wit, _fwd = _case(mc)
    n_prompt = len(SYS) + len(REQ)
    tb = {"prefill_cnt": n_prompt, "decode_start": n_prompt - 1, "decode_cnt": len(COT + VIS + STOP), "n_exec": tr.n_exec}
    items, _ = MOE.derive_unified_ffn_draws(ENV, mc, stmt.spot_seed_fp4(), tb)
    x = next(it for it in items if mc.layer_meta[it["l"]]["is_moe"])
    rec = tr.moe_rec[(x["t"], x["l"])]
    y = np.asarray(rec["router_y_obs"], dtype=np.int64).copy()
    E = int(mc.layer_meta[x["l"]]["n_experts"])
    worst = min(range(E), key=lambda e: int(y[e]))
    y[worst] = int(np.max(y)) + 4096              # far outside any certified box: the worst expert now ranks first
    tr.moe_rec[(x["t"], x["l"])] = dict(rec, router_y_obs=y)
    with pytest.raises(Z.ProofError):
        A._capture_built_circuit(ENV, stmt, wit)
    old = Z.FORCE
    Z.FORCE = True
    try:
        cir = A._capture_built_circuit(ENV, stmt, wit)
        art = LV3.compile_and_prove_llm_v3(ENV, stmt, wit, engine=_engine(), queries=128, rng=np.random.default_rng(3))
    finally:
        Z.FORCE = old
    ok, bad = A._eval_scalar_checks(cir, idx_cache=A._precompute_audit_index(cir))
    assert not ok and any(("moe.router" in b) or ("moe.dom" in b) or ("moe.s8" in b) for b in bad), bad[:8]
    assert _verify_dual(art, stmt).startswith("REJECTED")


def _verify_raw(art, root: bytes) -> str:
    try:
        v_py = py_verify_r2(art.container, art.desc, raw_pub=art.public_inputs, expected_circuit_root=root,
                            expected_stmt_digest=art.stmt_digest)
    except Reject as e:
        v_py = f"REJECTED: {e.code}"
    with tempfile.TemporaryDirectory() as td:
        pc, pd, pp = Path(td) / "proof.fpn2", Path(td) / "desc.bin", Path(td) / "pub.bin"
        pc.write_bytes(art.container)
        pd.write_bytes(art.desc)
        pp.write_bytes(art.public_inputs)
        res = subprocess.run([str(RUST_BIN), str(pc), "--circuit-desc", str(pd), "--public-inputs", str(pp),
                              "--circuit-root", root.hex(), "--stmt-digest", art.stmt_digest.hex()],
                             capture_output=True, text=True, timeout=600)
        v_rs = (res.stdout.strip() or res.stderr.strip()).splitlines()[-1]
    assert v_rs == v_py, f"Rust ({v_rs}) != Python ({v_py})"
    return v_rs

# =====================================================================================================================
# 6. Attention-sink partition gadget
# =====================================================================================================================
def _sink_proof(force_r14_off: int = 0):
    ctx = G.Ctx(True)
    cir = ctx.cir
    LG.add_rng128_and_exp14_tables(ctx, cir)
    rng = np.random.default_rng(5)
    n = 16
    sp = ctx.space("sink", [("r", 6)], padded=False, content=n)
    lse8 = rng.integers(-2000, 2000, n)
    sink8 = rng.integers(-1500, 1500, n)
    hs = np.array([1] * 12 + [0] * 4)
    c_l = sp.col("lse8", lse8)
    c_s = sp.col("sink8", sink8)
    c_h = sp.col("hs", hs)
    sp.zero(c_h.ex * (c_h.ex - Z.Ex.const(1)), tag="hs_bool")
    c_r14, r14, c_lt, lt = MOE.add_attention_sink_lse_term(ctx, cir, tag="snk", sp_row=sp, c_lse8=c_l, lse8_vals=lse8,
                                                           c_sink8=c_s, sink8_vals=sink8, c_has_sink=c_h,
                                                           has_sink_vals=hs)
    exact = 1.0 / (1.0 + np.exp(-(lse8 - sink8) / 256.0))
    assert np.all(np.abs(r14[:12] - np.rint(exact[:12] * 16384)) <= 2) and np.all(r14[12:] == 16384)
    lse_true = np.log(np.exp(lse8 / 256.0) + np.exp(sink8 / 256.0)) * 256.0
    # |lse_tot error| <= rounding of the exp14 inverse: ~256 * (1.5 / r14) natural-log Q8 units (+2)
    assert np.all(np.abs(lt[:12] - lse_true[:12]) <= 2.0 + 400.0 / r14[:12])
    if force_r14_off:
        c_r14.setv(r14 + force_r14_off)
    return R2.prove_relation2_multiphase(cir, [(1, 0, None)], {}, b"sink-gadget", public_vals=[], queries=128,
                                         gkr_masks=8, rng=np.random.default_rng(1), engine=_engine())


def test_attention_sink_partition_gadget_proof_and_forgery():
    _need_rust()
    art = _sink_proof()
    assert _verify_raw(art, art.circuit_root) == "VERIFIED"
    old = Z.FORCE
    Z.FORCE = True
    try:
        bad = _sink_proof(force_r14_off=40)
    finally:
        Z.FORCE = old
    assert _verify_raw(bad, art.circuit_root).startswith("REJECTED")


# =====================================================================================================================
# 7. Legacy v1 retirement
# =====================================================================================================================
def test_legacy_flashprove_next_fully_retired():
    assert not (ROOT / "flashprove_next").exists()
    offenders = []
    for top in ("prover", "serve", "verifier", "tests", "integrations", "bench", "benchmarks", "specs", "scripts",
                "demo", "lean"):
        for p_ in (ROOT / top).rglob("*.py") if (ROOT / top).exists() else ():
            if ".lake" in p_.parts or not p_.is_file():
                continue
            tree = ast.parse(p_.read_text(encoding="utf-8"), filename=str(p_))
            for node in ast.walk(tree):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
                if any(m.split(".")[0] == "flashprove_next" for m in mods):
                    offenders.append(str(p_.relative_to(ROOT)))
    assert not offenders, offenders
    pyproj = (ROOT / "pyproject.toml").read_text()
    assert "flashprove_next" not in pyproj


# =====================================================================================================================
# 8. PageStore bridge: unified trace from bf16-captured rows (residuals NEVER recomputed)
# =====================================================================================================================
def _to_bf16_u16(x):
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float32)).view(np.uint32)
    return ((a + np.uint32(0x7FFF) + ((a >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def _dev_and_backend():
    import os
    if os.environ.get("FPN_GPU") == "1":
        from prover.fpn_prover.backend import field_gpu as FG
        return "cuda", FG.GpuBackend()
    return "cpu", None


@pytest.mark.parametrize("fam", ["dense", "llama3", "qwen3moe_fp8", "gptoss_mxfp4", "deepseek_v2_softmax"])
def test_pagestore_unified_bridge_bf16_capture(ckpts, commits, fam):
    import test_llm_v3_soundness_audit as A
    from prover.fpn_prover.runtime import pagestore_bridge as PB
    from serve.fpn_serve.capture import ports as PT
    mc = commits[fam]
    g = mc.geom
    _tr, _dt, stmt0, _w0, fwd = _case(mc)
    meta = mc.layer_meta[-1]
    is_mla = int(mc.cfg_vals["attn_kind"]) == 1
    vh = int(mc.cfg_vals["v_head_dim"]) if is_mla else g.head_dim
    flags = tuple(bool(m_["is_moe"]) for m_ in mc.layer_meta)
    dense = not any(flags)
    if dense:       # dense capture: the exact down-projection input `a` of every layer is captured (capture_act)
        dims = PT.ModelDims(g.n_layers, g.d_model, g.n_q_heads, g.n_kv_heads, g.head_dim,
                            int(mc.layer_meta[0]["d_ffs"]), None, "synthetic", None, g.head_dim, vh, int(is_mla))
    else:
        dims = PT.ModelDims(g.n_layers, g.d_model, g.n_q_heads, g.n_kv_heads, g.head_dim, 0,
                            PT.MoEDims(meta["n_experts"], meta["top_k"], meta["d_ffe"]), "synthetic",
                            None if all(flags) else flags, g.head_dim, vh, int(is_mla))
    lay = PT.CaptureLayout.build(dims, PT.CaptureOptions(capture_act=dense, capture_norm_outputs=False))
    n = fwd["h_in"][0].shape[0]
    rows = np.zeros((n, lay.row_u16), dtype=np.uint16)

    def put(kind, layer, val):
        s = lay.slot(kind, layer)
        rows[:, s.offset:s.offset + val.shape[1]] = val

    for li in range(g.n_layers):
        put("h_in", li, _to_bf16_u16(fwd["h_in"][li]))
        put("h_mid", li, _to_bf16_u16(fwd["h_mid"][li]))
        o_eng = fwd["o_attn"][li].reshape(n, g.n_q_heads, g.head_dim)[..., :vh].reshape(n, -1)   # vLLM o_proj input
        put("o", li, _to_bf16_u16(o_eng))
        put("q", li, _to_bf16_u16(fwd["q_post"][li].reshape(n, -1)))
        s = lay.slot("lse", li)
        rows[:, s.offset:s.offset + s.width] = np.ascontiguousarray(fwd["lse"][li].astype(np.float32)).view(np.uint16)
        if lay.has("expert_ids", li):
            put("expert_ids", li, np.array([list(fwd["moe_rec"][(t, li)]["ids"])[::-1] for t in range(n)],
                                           dtype=np.uint16))
        if lay.has("a", li):
            put("a", li, _to_bf16_u16(fwd["ffn"][li]["a_shared"]))
    put("h_L", g.n_layers, _to_bf16_u16(fwd["h_in"][g.n_layers]))
    n_prompt = len(SYS) + len(REQ)
    gen = COT + VIS + STOP
    from prover.fpn_prover.runtime import unified_weights as UW
    dev, Bk = _dev_and_backend()
    wts = UW.NativeCheckpointWeights(ckpts[fam], device=dev)
    seed = bytes(range(32))
    tr = PB.build_unified_trace_from_pagestore(rows, lay, ENV, mc, wts, n_prompt=n_prompt, gen_tokens=gen,
                                               salt_seed=seed, B=Bk)
    # online root-only == offline full commitment, bit for bit (same leaves, same seed-derived salts)
    r_only, s_only = PB.build_unified_trace_from_pagestore(rows, lay, ENV, mc, wts, n_prompt=n_prompt, gen_tokens=gen,
                                                           salt_seed=seed, root_only=True, B=Bk)
    assert s_only == seed and tuple(r_only) == tuple(tr.trace_root)
    # the trace's residual stream IS the captured bf16 stream (never recomputed)
    assert np.array_equal(tr.h_in_i16[:, 1], FTC.quantize_rows_dyadic(
        PB._bf16_u16_to_f32(rows[:, lay.slot("h_in", 1).offset:lay.slot("h_in", 1).offset + g.d_model]),
        MENV.k_tile)[0])
    st_d = {k: v for k, v in stmt0.__dict__.items()}
    st_d["trace_root"] = tr.trace_root
    nh = REQ + gen
    rd = st_d
    st_new, nxt = FTC.compute_st_new_fp4(
        stmt0.st_prev_fp4(), mc.model_id, tr.trace_root, stmt0.dfa_root, req_horner_digest_fp2=stmt0.req_digest_fp2(),
        vis_horner_digest_fp2=stmt0.vis_digest_fp2(), n_req=len(REQ), n_vis=len(VIS), finish_reason=0,
        max_tokens=stmt0.max_tokens, temperature_scaled=stmt0.temperature_scaled, top_p_scaled=stmt0.top_p_scaled,
        dfa_active=0, hist_blocks=ENV.hist_blocks, next_hist_tokens=nh, return_words=True)
    rd["st_new"] = FTC.FullInferenceStatement._root_bytes(st_new)
    stmt = FTC.FullInferenceStatement(**rd)
    wit = FW.extract_welded_witness(ENV, stmt, mc, tr, None, cot_tokens=COT, stop_tokens=STOP, next_st_words=nxt)
    cir = A._capture_built_circuit(ENV, stmt, wit)
    ok, bad = A._eval_scalar_checks(cir, idx_cache=A._precompute_audit_index(cir))
    assert ok, bad[:10]
    # h_mid[l] and h_in[l + 1] of the trace ARE the captured PageStore rows (vLLM GPU outputs), for every layer
    def _cap(kind, layer):
        s_ = lay.slot(kind, layer)
        return FTC.quantize_rows_dyadic(PB._bf16_u16_to_f32(rows[:, s_.offset:s_.offset + g.d_model]), MENV.k_tile)[0]

    for li in range(g.n_layers):
        assert np.array_equal(tr.h_mid_i16[:, li], _cap("h_mid", li)), ("h_mid", li)
        nxt = _cap("h_in", li + 1) if li + 1 < g.n_layers else _cap("h_L", g.n_layers)
        assert np.array_equal(tr.h_in_i16[:, li + 1], nxt), ("h_in", li + 1)


# =====================================================================================================================
# 9. Exact YaRN RoPE (gpt-oss / DeepSeek) + signed_i14 headroom
# =====================================================================================================================
def _hf_yarn_reference(rs: dict, dim: int, base: float):
    """Independent transcription of HF `transformers._compute_yarn_parameters` (float64)."""
    import math
    factor = rs["factor"]

    def get_mscale(scale, mscale=1.0):
        return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0

    if rs.get("mscale") and rs.get("mscale_all_dim"):
        att = get_mscale(factor, rs["mscale"]) / get_mscale(factor, rs["mscale_all_dim"])
    else:
        att = get_mscale(factor)

    def corr_dim(n_rot):
        return (dim * math.log(rs["original_max_position_embeddings"] / (n_rot * 2 * math.pi))) / (2 * math.log(base))

    low, high = corr_dim(rs.get("beta_fast", 32)), corr_dim(rs.get("beta_slow", 1))
    if rs.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001
    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / (high - low), 0, 1)
    extra = 1 - ramp
    inv = (1.0 / (factor * pos_freqs)) * (1 - extra) + (1.0 / pos_freqs) * extra
    return inv, att


def test_yarn_rope_exact_and_signed_i14_headroom(commits):
    import math
    # gpt-oss-20b: rope_theta 150000, head_dim 64, factor 32, truncate=False
    cfg = {"rope_scaling": dict(GPTOSS_YARN)}
    inv, msc, sm = FMC.rope_frequencies(cfg, 64, 150000.0)
    inv_ref, att_ref = _hf_yarn_reference(GPTOSS_YARN, 64, 150000.0)
    assert np.allclose(inv, inv_ref, rtol=0, atol=1e-15) and abs(msc - att_ref) < 1e-15 and sm == 1.0
    assert abs(msc - (0.1 * math.log(32.0) + 1.0)) < 1e-15
    assert int(round(msc * FMC.ROPE_SCALE)) == 11031 < (1 << 14) - 1
    rc, rs_ = FMC.build_rope_tables(4096, 64, 64, 150000.0, cfg)
    assert int(np.abs(rc).max()) == 11031 and int(np.abs(rs_).max()) <= 11031
    # DeepSeek-V2-Lite: mscale == mscale_all_dim -> unit cos/sin factor, softmax scale x mscale_all^2
    ds = {"beta_fast": 32, "beta_slow": 1, "factor": 40, "mscale": 0.707, "mscale_all_dim": 0.707,
          "original_max_position_embeddings": 4096, "type": "yarn"}
    inv, msc, sm = FMC.rope_frequencies({"rope_scaling": ds}, 64, 10000.0)
    inv_ref, att_ref = _hf_yarn_reference(ds, 64, 10000.0)
    assert np.allclose(inv, inv_ref, rtol=0, atol=1e-15) and abs(msc - 1.0) < 1e-12
    assert abs(sm - (0.1 * 0.707 * math.log(40) + 1.0) ** 2) < 1e-12
    # MLA tables: identity on the qk_nope coordinates (zero extra RoPE constraints)
    rc, rs_ = FMC.build_rope_tables(32, 192, 64, 10000.0, {"rope_scaling": ds}, rope_offset=128)
    assert np.all(rc[:, :128] == FMC.ROPE_SCALE) and np.all(rs_[:, :128] == 0)
    # committed synthetic gpt-oss table == the YaRN table
    mc = commits["gptoss_mxfp4"]
    rc, rs_ = FMC.build_rope_tables(ENV.t_pad, MENV.head_dim_max, HD, 150000.0, cfg)
    assert np.array_equal(mc.rope_cos_q13, rc) and np.array_equal(mc.rope_sin_q13, rs_)
    assert int(mc.rope_cos_q13[0, 0]) == 11031


# =====================================================================================================================
# 10. Soundness regressions: DeepSeek MLA router certified-box tie vs non-tie mismatch + ResourceBudget VRAM partition
# =====================================================================================================================
def _build_pagestore_rows(mc, fwd):
    from serve.fpn_serve.capture import ports as PT
    g = mc.geom
    meta = mc.layer_meta[-1]
    is_mla = int(mc.cfg_vals["attn_kind"]) == 1
    vh = int(mc.cfg_vals["v_head_dim"]) if is_mla else g.head_dim
    flags = tuple(bool(m_["is_moe"]) for m_ in mc.layer_meta)
    dense = not any(flags)
    if dense:       # dense capture: the exact down-projection input `a` of every layer is captured (capture_act)
        dims = PT.ModelDims(g.n_layers, g.d_model, g.n_q_heads, g.n_kv_heads, g.head_dim,
                            int(mc.layer_meta[0]["d_ffs"]), None, "synthetic", None, g.head_dim, vh, int(is_mla))
    else:
        dims = PT.ModelDims(g.n_layers, g.d_model, g.n_q_heads, g.n_kv_heads, g.head_dim, 0,
                            PT.MoEDims(meta["n_experts"], meta["top_k"], meta["d_ffe"]), "synthetic",
                            None if all(flags) else flags, g.head_dim, vh, int(is_mla))
    lay = PT.CaptureLayout.build(dims, PT.CaptureOptions(capture_act=dense, capture_norm_outputs=False))
    n = fwd["h_in"][0].shape[0]
    rows = np.zeros((n, lay.row_u16), dtype=np.uint16)

    def put(kind, layer, val):
        s = lay.slot(kind, layer)
        rows[:, s.offset:s.offset + val.shape[1]] = val

    for li in range(g.n_layers):
        put("h_in", li, _to_bf16_u16(fwd["h_in"][li]))
        put("h_mid", li, _to_bf16_u16(fwd["h_mid"][li]))
        o_eng = fwd["o_attn"][li].reshape(n, g.n_q_heads, g.head_dim)[..., :vh].reshape(n, -1)
        put("o", li, _to_bf16_u16(o_eng))
        put("q", li, _to_bf16_u16(fwd["q_post"][li].reshape(n, -1)))
        s = lay.slot("lse", li)
        rows[:, s.offset:s.offset + s.width] = np.ascontiguousarray(fwd["lse"][li].astype(np.float32)).view(np.uint16)
        if lay.has("expert_ids", li):
            put("expert_ids", li, np.array([[fwd["moe_rec"][(t, li)]["ids"][j] for j in range(meta["top_k"])]
                                            for t in range(n)], dtype=np.uint16))
    put("h_L", g.n_layers, _to_bf16_u16(fwd["h_in"][g.n_layers]))
    return rows, lay


def test_deepseek_router_certified_box_tie_reconciles_and_verifies_rust_and_python(ckpts, tmp_path):
    """Honest DeepSeek-V2 MLA near-tie regression: when two experts sit within the circuit's own certified router
    GEMM rounding box (`|delta| < rad`), `pagestore_bridge` reconciles strictly inside `[cen_q - rad, cen_q + rad]`
    (ZERO relaxation of any circuit constraint), and BOTH Rust `fpn-verify` and detached Python verify `VERIFIED`."""
    import shutil
    from prover.fpn_prover.runtime import pagestore_bridge as PB

    # Copy the synthetic DeepSeek-V2 MLA checkpoint and create a genuine near-tie at layer 1 top-k / (k+1) boundary
    d_ck = tmp_path / "ds_tie"
    shutil.copytree(ckpts["deepseek_v2_softmax"], d_ck)
    mc = FMC.MoEModelCommitment.build_from_safetensors(d_ck, MENV, max_layers=ENV.max_layers,
                                                       max_rope_pos=ENV.t_pad, sys_tokens=SYS)
    _tr, _dt, stmt0, _w0, fwd = _case(mc)
    li = 1  # MoE layer (layer 0 is dense)
    meta = mc.layer_meta[li]
    E, k = int(meta["n_experts"]), int(meta["top_k"])
    ex_post = int(mc.norm_ex_biased[2 * li + 1])
    t_tie = 0
    xm0 = fwd["x_mlp"][li][t_tie].astype(np.float64)

    # Identify exact k-th and (k+1)-th experts at token 0 and construct a near-tie inside `gemm_certified_radius`
    rec0 = fwd["moe_rec"][(t_tie, li)]
    y0 = rec0["router_y_obs"]
    ey_r = int(rec0["ey_r"])
    order = sorted(range(E), key=lambda e: (-int(y0[e]), e))
    e_k, e_next = order[k - 1], order[k]
    # Perturb router row `e_next` in the checkpoint shard to sit strictly inside `rad` below `e_k` (near-tie)
    rkey = f"model.layers.{li}.mlp.gate.weight"
    st_dir = FMC.SafetensorsDir(d_ck)
    st_path = d_ck / st_dir.wmap[rkey]
    with open(st_path, "rb") as fh:
        import json, struct
        hlen = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hlen))
        blob = bytearray(fh.read())
    lo_b, hi_b = hdr[rkey]["data_offsets"]
    r_u16 = np.frombuffer(blob[lo_b:hi_b], dtype=np.uint16).reshape(hdr[rkey]["shape"]).copy()
    r_f32 = (r_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    # Set row `e_next` = row `e_k` scaled down by 1e-3 so `e_k` barely beats `e_next` in FP64 (within certified box!)
    r_f32[e_next] = r_f32[e_k] * np.float32(0.999)
    r_new_u16 = (r_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    blob[lo_b:hi_b] = r_new_u16.tobytes()
    with open(st_path, "wb") as fh:
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        fh.write(blob)

    mc_tie = FMC.MoEModelCommitment.build_from_safetensors(d_ck, MENV, max_layers=ENV.max_layers,
                                                           max_rope_pos=ENV.t_pad, sys_tokens=SYS)
    _tr2, _dt2, stmt2, _w2, fwd2 = _case(mc_tie)
    # Verify FP64 picks `e_k` while `e_next` sits strictly inside the certified router GEMM box
    rec_orig = fwd2["moe_rec"][(t_tie, li)]
    ids_orig = list(rec_orig["ids"])
    assert e_k in ids_orig and e_next not in ids_orig
    cap_swapped = [e_next if e == e_k else e for e in ids_orig]

    # Recompute token 0 layer 1 residual with `cap_swapped` (as live vLLM GPU BF16 would emit)
    rec_cap = MOE.moe_reference_forward(mc_tie, li, fwd2["x_mlp"][li][t_tie], int(mc_tie.norm_ex_biased[2 * li + 1]),
                                        captured_ids=cap_swapped)
    assert "router_tie_reconciled" in rec_cap
    assert sorted(rec_cap["ids"]) == sorted(cap_swapped)
    assert rec_cap["router_tie_reconciled"]["delta_over_rad"] <= 1.0

    rows, lay = _build_pagestore_rows(mc_tie, fwd2)
    # Replace token 0 layer 1 captured expert_ids and resulting next residual stream with the tied GPU branch
    s_eid = lay.slot("expert_ids", li)
    rows[t_tie, s_eid.offset:s_eid.offset + k] = np.array(cap_swapped, dtype=np.uint16)
    h_next_tie = fwd2["h_mid"][li][t_tie].astype(np.float64) + rec_cap["y"]
    s_hl = lay.slot("h_L", mc_tie.geom.n_layers)
    rows[t_tie, s_hl.offset:s_hl.offset + mc_tie.geom.d_model] = _to_bf16_u16(h_next_tie[None, :])[0]

    n_prompt = len(SYS) + len(REQ)
    gen = COT + VIS + STOP
    from prover.fpn_prover.runtime import unified_trace as UT
    from prover.fpn_prover.runtime import unified_weights as UW
    dev, Bk = _dev_and_backend()
    tr_b = PB.build_unified_trace_from_pagestore(rows, lay, ENV, mc_tie, UW.NativeCheckpointWeights(d_ck, device=dev),
                                                 n_prompt=n_prompt, gen_tokens=gen, B=Bk)
    aud = UT.audit_router_ties(tr_b)
    assert aud["tie_reconciled_sites"] >= 1 and aud["tie_rate"] > 0.0
    assert any(r["token"] == t_tie and r["layer"] == li for r in aud["examples"])
    assert aud["max_delta_over_rad"] <= 1.0

    # Full honest proof -> Rust fpn-verify + detached Python verifier MUST both VERIFIED with ZERO circuit relaxation!
    st_d = {k_: v_ for k_, v_ in stmt2.__dict__.items()}
    st_d["trace_root"] = tr_b.trace_root
    st_new, nxt = FTC.compute_st_new_fp4(
        stmt2.st_prev_fp4(), mc_tie.model_id, tr_b.trace_root, stmt2.dfa_root,
        req_horner_digest_fp2=stmt2.req_digest_fp2(), vis_horner_digest_fp2=stmt2.vis_digest_fp2(),
        n_req=len(REQ), n_vis=len(VIS), finish_reason=0, max_tokens=stmt2.max_tokens,
        temperature_scaled=stmt2.temperature_scaled, top_p_scaled=stmt2.top_p_scaled,
        dfa_active=0, hist_blocks=ENV.hist_blocks, next_hist_tokens=REQ + gen, return_words=True)
    st_d["st_new"] = FTC.FullInferenceStatement._root_bytes(st_new)
    stmt_b = FTC.FullInferenceStatement(**st_d)
    wit_b = FW.extract_welded_witness(ENV, stmt_b, mc_tie, tr_b, None, cot_tokens=COT, stop_tokens=STOP,
                                      next_st_words=nxt)
    eng = _engine()
    art = LV3.compile_and_prove_llm_v3(ENV, stmt_b, wit_b, engine=eng, queries=128, rng=np.random.default_rng(7))
    assert _verify_dual(art, stmt_b) == "VERIFIED", "Honest DeepSeek near-tie proof failed dual verification"


def test_deepseek_router_non_tie_captured_mismatch_rejected_fail_closed_and_in_circuit(commits):
    """Adversarial routing regression: swapping a captured expert for a non-top-k expert OUTSIDE the circuit's
    certified router GEMM box MUST be rejected (a) fail-closed by `pagestore_bridge` AND (b) by BOTH Rust and
    detached Python verifiers if forced directly into a forged witness."""
    from prover.fpn_prover.runtime import pagestore_bridge as PB

    mc = commits["deepseek_v2_softmax"]
    _tr, _dt, stmt0, _w0, fwd = _case(mc)
    li = 1
    meta = mc.layer_meta[li]
    E, k = int(meta["n_experts"]), int(meta["top_k"])
    rows, lay = _build_pagestore_rows(mc, fwd)

    # (a) Pick the lowest-ranked expert (far outside the certified GEMM box) and inject it into captured expert_ids
    rec0 = fwd["moe_rec"][(0, li)]
    worst_e = sorted(range(E), key=lambda e: (-int(rec0["route"]["sel"][e]), e))[-1]
    assert worst_e not in rec0["ids"]
    bad_ids = [worst_e] + list(rec0["ids"][1:])
    s_eid = lay.slot("expert_ids", li)
    rows[0, s_eid.offset:s_eid.offset + k] = np.array(bad_ids, dtype=np.uint16)

    from prover.fpn_prover.runtime import unified_trace as UT
    tr_bad = PB.build_unified_trace_from_pagestore(rows, lay, ENV, mc, UT.CommittedWeights(mc),
                                                   n_prompt=len(SYS) + len(REQ), gen_tokens=COT + VIS + STOP)
    with pytest.raises(ValueError, match="CANNOT be top-"):
        UT.audit_router_ties(tr_bad)
    with pytest.raises(ValueError, match="CANNOT be top-"):
        _ = tr_bad.moe_rec[(0, li)]          # the witness builder fails closed on the same (t, l)

    # (b) Even bypassing pagestore_bridge with a forced witness, honest prover refuses AND both verifiers REJECT
    import test_llm_v3_soundness_audit as A
    eng = _engine()
    n_prompt = len(SYS) + len(REQ)
    tb = {"prefill_cnt": n_prompt, "decode_start": n_prompt - 1, "decode_cnt": len(COT + VIS + STOP),
          "n_exec": n_prompt + len(COT + VIS + STOP) - 1}
    st_c = w_c = None
    for seed_b in (b"\x11" * 32, b"\x22" * 32, b"\x33" * 32, b"\x44" * 32, b"\x55" * 32, b"\x66" * 32,
                   b"\x77" * 32, b"\x88" * 32):
        _tr_c, _dt_c, st_try, w_try, _f_c = FW.build_unified_case(
            ENV, mc, req_tokens=REQ, cot_tokens=COT, vis_tokens=VIS, stop_tokens=STOP,
            ffn_cheat={"wrong_expert": (0, -1)}, c_ext=seed_b,
        )
        items_d, _ = MOE.derive_unified_ffn_draws(ENV, mc, st_try.spot_seed_fp4(), tb)
        if any(int(x["l"]) == li for x in items_d):
            st_c, w_c = st_try, w_try
            break
    assert st_c is not None, "expected at least one challenge drawing MoE layer 1"
    with pytest.raises(Z.ProofError):
        A._capture_built_circuit(ENV, st_c, w_c)
    old_f = Z.FORCE
    Z.FORCE = True
    try:
        art_c = LV3.compile_and_prove_llm_v3(ENV, st_c, w_c, engine=eng, queries=128, rng=np.random.default_rng(7))
    finally:
        Z.FORCE = old_f
    assert _verify_dual(art_c, st_c).startswith("REJECTED"), "Forged DeepSeek non-top-k routing escaped verification!"


def test_lazy_layer_tile_store_bit_exact_with_in_memory_commitment(ckpts):
    """Streaming `_LazyLayerTileStore` (used on 20B–30B+ checkpoints to stay ~4–5 GiB RAM instead of 60–120 GiB)
    MUST match in-memory `MoEModelCommitment` bit-for-bit on every tile, matrix, opening, Merkle root, and
    scalar-for-scalar reconciliation."""
    for fam in ("deepseek_v2_softmax", "gptoss_mxfp4"):
        d_ck = ckpts[fam]
        mc_mem = FMC.MoEModelCommitment.build_from_safetensors(
            d_ck, MENV, max_layers=ENV.max_layers, max_rope_pos=ENV.t_pad, sys_tokens=SYS,
        )
        meta, read_layer, read_tail, _cov = FMC._stream_moe_logical_model(d_ck)
        dig = FMC.compute_safetensors_native_digest_fp2_numpy(d_ck)
        stream_model = dict(
            meta, layers=(read_layer(li) for li in range(meta["n_layers"])),
            _read_tail=read_tail, _stream_model_dir=Path(d_ck),
        )
        mc_lazy = FMC.MoEModelCommitment.build_from_logical(
            stream_model, MENV, max_layers=ENV.max_layers, max_rope_pos=ENV.t_pad,
            native_digest_fp2=dig, salts=mc_mem.salts(), sys_tokens=SYS, _force_lazy_tiles=True,
        )
        assert isinstance(mc_lazy.tiles_i16, FMC._LazyLayerTileStore)
        assert mc_lazy.model_id == mc_mem.model_id, f"{fam}: lazy vs in-memory model_id mismatch"
        assert np.array_equal(mc_lazy.tiles_i16[:], mc_mem.tiles_i16[:])
        for idx in (0, mc_mem.n_tiles // 2, mc_mem.n_tiles - 1):
            assert np.array_equal(mc_lazy.open_tile(idx)["w_tile"], mc_mem.open_tile(idx)["w_tile"])
        assert np.array_equal(mc_lazy.router_matrix(1), mc_mem.router_matrix(1))
        rep = mc_lazy.verify_leaf_manifest_against_safetensors(d_ck)
        assert rep["coverage_pct"] == 100.0 and rep["gaps_or_overlaps"] == 0 and rep["merkle_root_rebuilt_verified"]
        # the streamed store pickles without its safetensors reader closure / decoded-layer LRU (prover hand-off,
        # separate-process profiling) and re-derives bit-identical tiles after the round trip
        import pickle
        ts2 = pickle.loads(pickle.dumps(mc_lazy.tiles_i16))
        assert ts2._read_layer is None and ts2._cache == {}
        assert np.array_equal(ts2[:], mc_mem.tiles_i16[:])


def test_resource_budget_prover_vram_partition_and_vcache_scope():
    """Hardware-agnostic ResourceBudget VRAM partition regression (covers 16 GiB consumer -> 84 GiB datacenter GPUs
    and both B=1 C3-MoE and B=16 C4 paths, with zero hardcoded VRAM caps in `dsl.py` / `relation2.py`)."""
    from prover.fpn_prover.runtime import budget as BG

    for preset_name in ("4070ti_super_16gb", "h100_80gb", "rtx6000d_84gb"):
        b = BG.ResourceBudget.preset(preset_name)
        for width in (1, 4, 8, 16):
            p = b.prover_vram_partition(width)
            eff = p["effective_vram_bytes"]
            # code_keep + total vcache across all threads + GKR headroom MUST stay <= 70% of effective VRAM
            total_reserved = p["code_keep_bytes"] + p["vcache_bytes"] * width + p["gkr_headroom_bytes"]
            assert total_reserved <= int(eff * 0.72), (preset_name, width, total_reserved, eff)
            if width >= 2:
                assert p["code_keep_bytes"] == 0

    # Verify `FPN_VRAM_LIMIT_GIB` env override propagates cleanly through `ResourceBudget.for_device`
    b_ov = BG.ResourceBudget.for_device(80 << 30, environ={"FPN_VRAM_LIMIT_GIB": "12.0"})
    assert abs(b_ov.vram_limit_gib - 12.0) < 1e-6
    assert b_ov.prover_vram_partition(1)["effective_vram_bytes"] == int(12.0 * BG.GIB)

    # Verify `dsl.vcache_budget` enforces exact LRU eviction cap
    vc = {}
    with Z.vcache_budget(64):
        Z._vcache_put(vc, "a", np.zeros(4, dtype=np.uint64))   # 32 B
        Z._vcache_put(vc, "b", np.zeros(4, dtype=np.uint64))   # 32 B (total 64 B)
        assert set(vc.keys()) == {"a", "b"}
        _ = Z._vcache_get(vc, "a")                             # refresh "a" -> "b" is LRU
        Z._vcache_put(vc, "c", np.zeros(4, dtype=np.uint64))   # evicts "b"
        assert set(vc.keys()) == {"a", "c"}



def test_const_prefix_sponge_shortcut_bit_identical():
    """The unified trace builder hashes all-zero-data leaves (empty FFN slot chunks, empty KV pages) from a cached
    constant-prefix sponge state; the digests MUST equal the full sponge over the complete leaf words."""
    import os
    from prover.fpn_prover.circuit import poseidon2_merkle as P2M
    from prover.fpn_prover.runtime import unified_trace as UT
    if os.environ.get("FPN_GPU") != "1":
        pytest.skip("GPU shortcut path")
    from prover.fpn_prover.backend import field_gpu as FG
    Bk = FG.GpuBackend()
    xp = Bk.xp
    rng = np.random.default_rng(9)
    for dom, n_blk in ((FTC.DOM_TR_MLP, 128), (FTC.DOM_TR_KV, 256), (FTC.DOM_TR_MLP, 8)):
        n = 37
        tail = rng.integers(0, 1 << 62, size=(n, 16), dtype=np.uint64) % np.uint64(FMC.P)
        tail[:, 12:] = 0
        words = np.zeros((n, n_blk * 8 + 16), dtype=np.uint64)
        words[:, :n_blk * 8] = int(P2M.pack4_i15(np.zeros(4, dtype=np.int64))[0])
        words[:, n_blk * 8:] = tail
        ref = P2M.sponge_hash_batch(words, domain=dom)
        got = UT._sponge_zero_data_leaves_gpu(Bk, xp, xp.asarray(tail), dom, n_blk).get()
        assert np.array_equal(ref, got), (dom, n_blk)


@pytest.mark.parametrize("fam", ["dense", "deepseek_v2_softmax"])
def test_frozen_unified_witness_replays_bit_identically(commits, fam):
    """One-shot NI compact jobs ship `freeze_unified_witness` (only the openings the circuit reads); the frozen witness
    must yield the IDENTICAL proof transcript inputs (same desc / root) and a VERIFIED proof, and pickle compactly."""
    import pickle
    mc = commits[fam]
    _tr, _dt, stmt, wit, _f = _case(mc)
    fro = FW.freeze_unified_witness(ENV, stmt, wit)
    blob_full = len(pickle.dumps(wit.unified["mc"], protocol=pickle.HIGHEST_PROTOCOL))
    blob_fro = len(pickle.dumps(fro, protocol=pickle.HIGHEST_PROTOCOL))
    fro = pickle.loads(pickle.dumps(fro, protocol=pickle.HIGHEST_PROTOCOL))
    eng = _engine()
    art = LV3.compile_and_prove_llm_v3(ENV, stmt, fro, engine=eng, queries=128, rng=np.random.default_rng(11))
    assert _verify_dual(art, stmt) == "VERIFIED"
    print(f"[frozen] {fam}: frozen witness {blob_fro} B vs full commitment pickle {blob_full} B")


def test_builder_gemm_and_row_reductions_are_batch_invariant():
    """The online batcher (M requests, M * N rows) and the offline prover (ONE request) must produce bit-identical
    projections / norms: a request's rows computed alone == the same rows inside a 32x larger batch at an arbitrary
    offset (cuBLAS / CUDA reductions pick kernels by shape; the builder pins one shape)."""
    torch = pytest.importorskip("torch")
    from prover.fpn_prover.runtime import unified_trace as UT
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(7)
    n, big, k, o = 112, 3584, 2560, 4096
    x_big = (torch.randn((big, k), generator=g) * 3).to(torch.bfloat16).to(dev)
    w = (torch.randn((o, k), generator=g) / 50).to(torch.bfloat16).to(dev)
    b = (torch.randn((o,), generator=g) / 10).to(torch.bfloat16).to(dev)
    gam = (torch.rand((k,), generator=g) + 0.5).to(dev)
    for off in (0, 1000, big - n):
        xs = x_big[off:off + n].clone()
        assert torch.equal(UT._lin(xs, w, b), UT._lin(x_big, w, b)[off:off + n])
        assert torch.equal(UT._lin(xs, w), UT._lin(x_big, w)[off:off + n])
        assert torch.equal(UT._rms64(xs.float(), gam), UT._rms64(x_big.float(), gam)[off:off + n])


def test_engine_lse_unit_resolution_with_and_without_sinks():
    """Engines report the softmax LSE in log2 (exp2 kernels) or natural log; the builder resolves the unit per request
    at t = 0 against the exact single-key reference -- on sink layers FlashAttention `s_aux` lse_tot = logaddexp(s0,
    sink), the one convention the capture emits on every row.  Ignoring the sink there flips the unit on gpt-oss-scale
    sinks (the real gpt-oss-20b honest request was refused by `atn.lse_sink`)."""
    import math as _m
    torch = pytest.importorskip("torch")
    from prover.fpn_prover.runtime import unified_trace as UT
    g = torch.Generator().manual_seed(3)
    M, nq = 6, 64
    s0 = torch.randn((M, nq), generator=g, dtype=torch.float64) - 2.0                   # t = 0 keys-only score
    sinks = torch.randn((nq,), generator=g, dtype=torch.float64) * 0.5 + 9.0            # sink-dominated t = 0
    tot = torch.logaddexp(s0, sinks[None, :])
    for unit, log2 in ((1.0, False), (1.0 / _m.log(2.0), True)):
        assert UT.resolve_engine_lse_unit(tot * unit, s0, sinks).tolist() == [log2] * M
    s0b = s0 + 10.0                                                                     # sink-free layer, real scale
    for unit, log2 in ((1.0, False), (1.0 / _m.log(2.0), True)):
        assert UT.resolve_engine_lse_unit(s0b * unit, s0b, None).tolist() == [log2] * M
    # the sink-blind reference misjudges a natural-log lse_tot as log2 on these sink-dominated rows
    assert UT.resolve_engine_lse_unit(tot, s0, None).tolist() != [False] * M


@pytest.mark.parametrize("fam", ["dense", "qwen2", "gptoss_mxfp4", "deepseek_v2_softmax"])
def test_batched_online_roots_equal_single_request_full_roots(ckpts, commits, fam):
    """The online `C_pre` batcher builds M requests of DIFFERENT lengths in ONE padded pass; every root must equal
    the request's own single-request full trace root (per-request exponents / LSE resolution / indices / salts)."""
    pytest.importorskip("torch")
    from prover.fpn_prover.runtime import unified_trace as UT
    from prover.fpn_prover.runtime import unified_weights as UW
    mc = commits[fam]
    dev, Bk = _dev_and_backend()
    wts = UW.NativeCheckpointWeights(ckpts[fam], device=dev)
    recs, seeds = [], []
    for k, (req, vis) in enumerate(((REQ, VIS), (REQ[:5], VIS[:1]), (REQ[:3], []))):
        fwd = FW.unified_reference_forward(mc, SYS + req + (COT + vis)[:-1] if vis else SYS + req)
        gen = (COT + vis) if vis else []
        rec = UT.record_from_reference(fwd, mc, n_prompt=len(SYS) + len(req), gen_tokens=gen)
        rec.q_raw = rec.k_raw = rec.v_raw = rec.k_post = rec.o_proj = None      # engine-capture shaped record
        rec.lse_maybe_log2 = True
        recs.append(rec)
        seeds.append(bytes([k + 1]) * 32)
    batched = UT.build_unified_traces(ENV, mc, recs, wts, salt_seeds=seeds, root_only=True, B=Bk)
    for rec, sd, (r_b, s_b) in zip(recs, seeds, batched):
        tr = UT.build_unified_trace(ENV, mc, rec, wts, salt_seed=sd, B=Bk)
        assert s_b == sd and tuple(r_b) == tuple(tr.trace_root)
